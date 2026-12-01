"""LLM client with exact token accounting.

Token counts come from the provider's usage metadata for every call, including
retries that returned an answer; thinking tokens (if a thinking budget is set)
are counted as output tokens. Decoding is deterministic (temperature 0, fixed
seed) and the model is pinned: there is no silent fallback to another model,
because a different model would not reproduce the submitted answers.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass

from .. import config


@dataclass
class LLMReply:
    text: str
    input_tokens: int
    output_tokens: int
    ms: int
    model: str
    retries: int = 0
    errors: tuple = ()

    def json(self):
        return parse_json(self.text)


def parse_json(text: str):
    t = text.strip()
    if t.startswith("```"):
        t = t.split("\n", 1)[1] if "\n" in t else t
        t = t.rsplit("```", 1)[0]
    t = t.strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        s, e = t.find("{"), t.rfind("}")
        if s >= 0 and e > s:
            return json.loads(t[s:e + 1])
        raise


class GeminiLLM:
    def __init__(self, model: str | None = None):
        from google import genai
        from google.genai import types

        hk = os.environ.get("HACKATHON_GEMINI_API_KEY", "").strip()
        keys = [hk] if hk else [os.environ.get(k, "").strip() for k in
                                ("GEMINI_API_KEY", "GEMINI_API_KEY_2", "GEMINI_API_KEY_3", "GEMINI_API_KEY_4")]
        self.keys = [k for k in keys if k]
        if not self.keys:
            raise RuntimeError("GEMINI_API_KEY is not set (see .env.example)")
        self.model = model or config.LLM_MODEL
        self._clients = [genai.Client(api_key=k, http_options=types.HttpOptions(timeout=90_000)) for k in self.keys]
        self._ki = 0
        self._spent: set[int] = set()

    def complete(self, system: str, prompt: str, max_output_tokens: int = 1200, json_mode: bool = True) -> LLMReply:
        from google.genai import types

        # max_output_tokens includes thinking tokens on Gemini, so the thinking budget is added on top
        budget = config.LLM_THINKING_BUDGET
        cfg = types.GenerateContentConfig(
            temperature=0.0, top_p=1.0, seed=7, max_output_tokens=max_output_tokens + max(budget, 0),
            system_instruction=system,
            response_mime_type="application/json" if json_mode else "text/plain",
            thinking_config=types.ThinkingConfig(thinking_budget=budget),
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )
        last = None
        errs: list[str] = []
        t0 = time.perf_counter()
        for attempt in range(8):
            live = [i for i in range(len(self._clients)) if i not in self._spent]
            if not live:
                raise RuntimeError(f"LLM daily quota exhausted on every configured key: {last}")
            if self._ki not in live:
                self._ki = live[0]
            client = self._clients[self._ki]
            try:
                r = client.models.generate_content(model=self.model, contents=prompt, config=cfg)
                um = r.usage_metadata
                inp = int(um.prompt_token_count or 0)
                out = int(um.candidates_token_count or 0) + int(getattr(um, "thoughts_token_count", 0) or 0)
                return LLMReply(r.text or "", inp, out, int(round((time.perf_counter() - t0) * 1000)), self.model,
                                attempt, tuple(errs))
            except Exception as exc:  # noqa: BLE001
                last = exc
                s = str(exc)
                errs.append(s[:60])
                if "PerDay" in s or "per day" in s.lower():
                    self._spent.add(self._ki)   # daily cap: this key is done for today, same model on the next key
                    continue
                if ("429" in s or "RESOURCE_EXHAUSTED" in s) and len(self._clients) > 1:
                    self._ki = (self._ki + 1) % len(self._clients)
                time.sleep(min(2 + attempt * 4, 30))
        raise RuntimeError(f"LLM call failed: {last}")


class GroqLLM:
    """Groq (OpenAI-compatible chat completions), e.g. openai/gpt-oss-120b.

    Reasoning tokens of reasoning models are part of completion_tokens and are
    counted as output tokens. Per-minute token limits are waited out using the
    server's retry-after; a per-day limit fails fast.
    """

    URL = "https://api.groq.com/openai/v1/chat/completions"

    def __init__(self, model: str | None = None):
        import requests

        keys = [os.environ.get(k, "").strip() for k in ("GROQ_API_KEY", "GROQ_API_KEY_2", "GROQ_API_KEY_3")]
        self.keys = [k for k in keys if k]
        if not self.keys:
            raise RuntimeError("GROQ_API_KEY is not set (see .env.example)")
        self.ki = 0   # key in use; same model on every key, so answers do not depend on the key
        self.model = model or config.LLM_MODEL
        self.session = requests.Session()

    def complete(self, system: str, prompt: str, max_output_tokens: int = 1200, json_mode: bool = True) -> LLMReply:
        body = {
            "model": self.model, "temperature": 0, "top_p": 1, "seed": 7,
            "max_completion_tokens": max_output_tokens + config.LLM_REASONING_TOKENS,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        }
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        if "gpt-oss" in self.model:
            body["reasoning_effort"] = config.LLM_REASONING_EFFORT
            body["include_reasoning"] = False
        t0 = time.perf_counter()
        errs: list[str] = []
        last = ""
        spent: set[int] = set()
        for attempt in range(10 + len(self.keys)):
            try:
                r = self.session.post(self.URL, json=body, timeout=120,
                                      headers={"Authorization": f"Bearer {self.keys[self.ki]}"})
            except Exception as exc:  # noqa: BLE001 - network blip
                last = str(exc)
                errs.append(last[:60])
                time.sleep(2 + attempt * 2)
                continue
            if r.ok:
                d = r.json()
                u = d.get("usage", {})
                text = d["choices"][0]["message"].get("content") or ""
                return LLMReply(text, int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)),
                                int(round((time.perf_counter() - t0) * 1000)), self.model, attempt, tuple(errs))
            last = f"{r.status_code} {r.text[:300]}"
            errs.append(last[:60])
            if r.status_code == 429:
                if "per day" in r.text.lower() or "(TPD)" in r.text or "(RPD)" in r.text:
                    spent.add(self.ki)
                    if len(spent) == len(self.keys):
                        raise RuntimeError(f"LLM daily limit reached: {last}")
                    self.ki = next(i for i in range(len(self.keys)) if i not in spent)
                    continue
                wait = r.headers.get("retry-after")
                time.sleep(min(float(wait) if wait else 5 + attempt * 3, 65) + 0.5)
            elif r.status_code == 400 and "json_validate_failed" in r.text:
                body.pop("response_format", None)   # model returned non-strict JSON; parse it ourselves
            else:
                time.sleep(2 + attempt * 2)
        raise RuntimeError(f"LLM call failed: {last}")


def make_llm():
    if config.LLM_PROVIDER == "gemini":
        return GeminiLLM()
    if config.LLM_PROVIDER == "groq":
        return GroqLLM()
    raise RuntimeError(f"unsupported LLM_PROVIDER {config.LLM_PROVIDER}")


_WS = re.compile(r"\s+")


def compact(obj, limit: int = 6000) -> str:
    """Compact JSON for prompts."""
    s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    return s if len(s) <= limit else s[:limit] + "...<truncated>"
