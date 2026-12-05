"""Plan -> query TigerGraph -> answer/verify loop with a live trace.

    plan (LLM)          picks 1-4 tool calls from the catalogue
    tools (TigerGraph)  each installed-query call is a trace step + query-log line
    llm_answer (LLM)    answers from the tool results, or asks for more calls
                        (at most MAX_ROUNDS answer rounds)
    verify (code)       citations must be doc_ids actually retrieved this run;
                        not_in_corpus forces a null answer; token sums are exact

The trace is appended to as each step finishes, never reconstructed.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from .. import config
from ..graph.client import TigerGraphClient, TigerGraphError, TigerGraphUnavailable
from .llm import compact, make_llm
from .prompts import ANSWER_SYSTEM, PLAN_SYSTEM
from .tools import TOOLS, ToolContext, catalog, run_tool

MAX_CALLS_PER_ROUND = 4
MAX_ROUNDS = 2          # answer rounds (each may request more calls once)
RESULT_CHARS = config.RESULT_CHARS      # per tool result in the answer prompt
EVIDENCE_CHARS = config.EVIDENCE_CHARS  # all tool results together
STATUSES = ("answered", "partial", "not_in_corpus")


def _metadata() -> tuple[str, str]:
    """Sport names and Games editions from the build's own vertex files."""
    bd = config.BUILD_DIR
    sports, games = [], []
    try:
        sports = sorted(l.split("\t")[1] for l in (bd / "Sport.tsv").read_text(encoding="utf-8").splitlines() if l)
        rows = [l.split("\t") for l in (bd / "Games.tsv").read_text(encoding="utf-8").splitlines() if l]
        for season in ("Summer", "Winter"):
            ys = sorted(int(r[1]) for r in rows if r[2] == season)
            games.append(f"{season}: " + ", ".join(map(str, ys)))
    except OSError:
        pass
    return ", ".join(sports), "; ".join(games)


class Agent:
    def __init__(self, client: TigerGraphClient | None = None, llm=None):
        self.client = client or TigerGraphClient()
        self.llm = llm or make_llm()
        sports, games = _metadata()
        self.plan_system = PLAN_SYSTEM.format(catalog=catalog(), sports=sports, games=games)
        self.answer_system = ANSWER_SYSTEM.format(tool_names=", ".join(TOOLS))

    # ------------------------------------------------------------------ main
    def answer(self, question: str, qid: str = "") -> dict:
        t0 = time.perf_counter()
        self._question = question
        trace: list[dict] = []
        self.client.context = {"qid": qid}

        def add(step: dict) -> None:
            step = {"step": len(trace) + 1, **step}
            trace.append(step)

        def on_tg(rec: dict) -> None:
            add({"tool": current_tool[0], "tigergraph": True, "query": rec["query"], "params": rec["params"],
                 "rows": rec["rows"], "ms": rec["ms"], "ts_start": rec["ts_start"], "call_id": rec["call_id"]})

        current_tool = [""]
        ctx = ToolContext(self.client, on_tg)

        # ---- plan
        rep = self.llm.complete(self.plan_system, f"Question: {question}", max_output_tokens=500)
        add({"tool": "plan", "tigergraph": False, "input_tokens": rep.input_tokens,
             "output_tokens": rep.output_tokens, "ms": rep.ms, "model": rep.model, "retries": rep.retries})
        try:
            calls = rep.json().get("calls", [])
        except Exception:  # noqa: BLE001
            calls = []
        if not calls:
            calls = [{"tool": "search_text", "args": {"query": question}}]

        evidence: list[str] = []
        final = None
        self._log_calls = []
        for rnd in range(MAX_ROUNDS + 1):
            evidence += self._execute(calls[:MAX_CALLS_PER_ROUND], ctx, current_tool)
            if rnd == 0:
                evidence += self._auto_evidence(ctx, current_tool)
            prompt = (f"Question: {question}\n\nTool results (retrieved from TigerGraph):\n" + _fit(evidence))
            if rnd == MAX_ROUNDS:
                prompt += "\n\nNo more tool calls are possible: give the final answer now."
            rep = self.llm.complete(self.answer_system, prompt, max_output_tokens=1800)
            add({"tool": "llm_answer", "tigergraph": False, "input_tokens": rep.input_tokens,
                 "output_tokens": rep.output_tokens, "ms": rep.ms, "model": rep.model, "retries": rep.retries})
            try:
                final = rep.json()
            except Exception:  # noqa: BLE001
                final = {"status": "not_in_corpus", "answer": None,
                         "explanation": "The model's answer could not be parsed.", "citations": []}
            more = final.get("more_calls") or []
            if (not more and final.get("status") == "not_in_corpus" and rnd < MAX_ROUNDS
                    and not any(n == "search_text" for n, _, _ in self._log_calls)):
                # absence check: never conclude "not in the corpus" before a full-text search
                more = [{"tool": "search_text", "args": {"query": question, "k": 6}}]
            if not more or rnd == MAX_ROUNDS:
                break
            calls = more

        # ---- verify (code, no LLM)
        t_v = time.perf_counter()
        status = final.get("status") if final.get("status") in STATUSES else "partial"
        answer = final.get("answer")
        status_rule = ""
        if status != "not_in_corpus" and _states_absence(answer):
            # a short answer whose only content is "not recorded / not confirmed" is a not_in_corpus answer
            status_rule = f"{status}->not_in_corpus (answer only states the fact is not recorded)"
            final["explanation"] = f"{answer} {final.get('explanation') or ''}".strip()
            status = "not_in_corpus"
        if (status != "not_in_corpus" and isinstance(answer, str) and _BARE_VERDICT.fullmatch(answer)
                and (final.get("explanation") or "").strip()):
            # a bare "Yes."/"No." is not self-contained: the verdict is followed by its stated reason
            status_rule = "bare verdict -> verdict + explanation"
            answer = f"{answer.strip().rstrip('.!')}. {final['explanation'].strip()}"
        if status == "not_in_corpus":
            answer = None
        cites = []
        for c in final.get("citations") or []:
            c = str(c).strip()
            if c in ctx.seen_docs and c not in cites:
                cites.append(c)
        add({"tool": "verify", "tigergraph": False, "ms": int(round((time.perf_counter() - t_v) * 1000)),
             "dropped_citations": [c for c in (final.get("citations") or []) if str(c).strip() not in cites],
             **({"status_rule": status_rule} if status_rule else {})})

        llm_steps = [s for s in trace if "input_tokens" in s]
        return {
            "qid": qid,
            "status": status,
            "answer": answer,
            "explanation": final.get("explanation") or "",
            "citations": cites,
            "input_tokens": sum(s["input_tokens"] for s in llm_steps),
            "output_tokens": sum(s["output_tokens"] for s in llm_steps),
            "latency_ms": int(round((time.perf_counter() - t0) * 1000)),
            "trace": trace,
        }

    # ------------------------------------------------------------------ tools
    def _execute(self, calls: list, ctx: ToolContext, current_tool: list) -> list[str]:
        out = []
        prev_ids: list[str] = []
        for call in calls:
            if not isinstance(call, dict):
                continue
            name = call.get("tool", "")
            args = dict(call.get("args") or {})
            for k, v in list(args.items()):
                if _is_prev(v):
                    args[k] = prev_ids[:6]
            if name in ("event_sources", "read_documents") and not args.get("focus"):
                args["focus"] = self._question   # pull question-relevant passages from long articles
            current_tool[0] = name
            try:
                res = run_tool(ctx, name, args)
            except TigerGraphError as exc:
                res = {"error": str(exc)[:300]}
            except TigerGraphUnavailable:
                raise                      # never answer without the graph
            except Exception as exc:  # noqa: BLE001 - bad args from the planner
                res = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
            prev_ids = _doc_ids(res)
            self._log_calls.append((name, args, res))
            out.append(f"### {name}({json.dumps(args, ensure_ascii=False)})\n{compact(res, RESULT_CHARS)}")
        return out

    def _auto_evidence(self, ctx: ToolContext, current_tool: list) -> list[str]:
        """Code-level evidence check (no LLM): make sure the source records about the
        events in play are in front of the answerer, even if the plan did not ask.

        Events in play = events returned by a narrow olympic_events lookup (<= 3) plus
        events that any retrieved passage's source record is linked to in the graph.
        """
        covered: set[str] = set()
        events: list[str] = []
        passage_docs: list[str] = []
        for name, args, res in self._log_calls:
            if not isinstance(res, dict):
                continue
            if name == "event_sources":
                covered |= {e.get("doc_id") for e in res.get("events", [])}
            elif name == "olympic_events" and 0 < len(res.get("events", [])) <= 3:
                events += [e["doc_id"] for e in res["events"]]
            elif name in ("search_text", "read_documents"):
                passage_docs += [p["doc_id"] for p in res.get("passages", [])]
        if passage_docs:
            current_tool[0] = "evidence_check"
            try:
                for blk in ctx.q("source_events", {"source_ids": sorted(set(passage_docs))}):
                    events += [v["v_id"] for v in blk.get("events", [])]
            except TigerGraphError:
                pass
        todo = [e for e in dict.fromkeys(events) if e not in covered][:3]
        if not todo:
            return []
        return self._execute([{"tool": "event_sources", "args": {"event_doc_ids": todo, "focus": self._question,
                                                                 "compact": True}}], ctx, current_tool)


def _fit(blocks: list[str], budget: int = EVIDENCE_CHARS) -> str:
    """Join tool results within a character budget, trimming the largest blocks first."""
    sizes = [len(b) for b in blocks]
    while sum(sizes) > budget:
        i = max(range(len(sizes)), key=lambda k: sizes[k])
        sizes[i] = max(600, int(sizes[i] * 0.85))
        if all(x <= 600 for x in sizes):
            break
    return "\n\n".join(b if len(b) <= n else b[:n] + "...<truncated>" for b, n in zip(blocks, sizes))


_ABSENCE = re.compile(r"\b(no|not|never)\b[^.;]{0,40}\b(recorded|confirmed|verified|documented|established|"
                      r"in the corpus|available)\b", re.I)


_BARE_VERDICT = re.compile(r"\s*(yes|no)\s*[.!]?\s*", re.I)


def _states_absence(answer) -> bool:
    """True for a short free-text answer that only says the asked-for fact is not recorded/confirmed.
    Reasoned verdicts ("No. ...", "Yes, ...") and structured answers are never affected."""
    return (isinstance(answer, str) and len(answer) < 200 and not re.match(r"\s*(yes|no)\s*[.,:;!]", answer, re.I)
            and bool(_ABSENCE.search(answer)))


def _is_prev(v) -> bool:
    """The planner refers to the previous call's doc_ids ("FROM_PREVIOUS", "<from previous>", [...])."""
    if isinstance(v, str):
        return "previous" in v.lower()
    if isinstance(v, list) and v:
        return all(isinstance(x, str) and "previous" in x.lower() for x in v)
    return False


def _doc_ids(res: dict) -> list[str]:
    ids: list[str] = []
    for key in ("events", "medals", "individual_medals", "team_medals", "repeat_winners", "films", "passages"):
        for r in res.get(key, []) if isinstance(res, dict) else []:
            d = r.get("doc_id") if isinstance(r, dict) else None
            if d and d not in ids:
                ids.append(d)
    return ids


def _answer_with_quota_pause(agent: Agent, question: str, qid: str, max_waits: int = 60) -> dict:
    """Answer one question; if the LLM provider's daily token budget is spent, wait
    between questions (outside the question's timing) and answer it again from scratch.
    The aborted attempt's TigerGraph calls stay in the query log; its trace is discarded."""
    import re as _re

    for _ in range(max_waits):
        try:
            return agent.answer(question, qid)
        except TigerGraphUnavailable as exc:
            # TigerGraph is down: wait for it to come back, then answer the question from scratch
            print(f"  [{qid}] {exc}; waiting for TigerGraph before retrying", flush=True)
            while not agent.client.ping():
                time.sleep(60)
            continue
        except RuntimeError as exc:
            msg = str(exc)
            if "daily limit" not in msg and "quota exhausted" not in msg:
                raise
            m = _re.search(r"try again in (?:(\d+)h)?(?:(\d+)m)?(?:([\d.]+)s)?", msg)
            wait = 600.0
            if m and any(m.groups()):
                wait = int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + float(m.group(3) or 0)
            wait = min(max(wait + 30, 60), 3600)
            print(f"  [{qid}] provider daily token limit reached; pausing {wait / 60:.1f} min before retrying",
                  flush=True)
            time.sleep(wait)
    raise RuntimeError(f"{qid}: gave up waiting for LLM quota")


def answer_file(questions: Path, out: Path, run_id: str) -> None:
    client = TigerGraphClient(run_id=run_id)
    mode = os.environ.get("PIPELINE", "agentic")
    if mode == "agentic":
        agent = Agent(client)
    else:   # comparison pipelines: rag | graphrag
        from .baselines import Baseline
        agent = Baseline(mode, client)
    qs = [json.loads(l) for l in questions.read_text(encoding="utf-8").splitlines() if l.strip()]
    t0 = time.time()
    done: dict[str, str] = {}
    if os.environ.get("RESUME") == "1" and out.exists():
        # continue an interrupted run (e.g. after an LLM provider daily limit): keep finished answers
        for line in out.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done[json.loads(line)["qid"]] = line
    with open(out, "w", encoding="utf-8") as fh:
        for i, q in enumerate(qs, 1):
            qid = q.get("qid", f"q{i}")
            if qid in done:
                fh.write(done[qid] + "\n")
                fh.flush()     # finished answers are on disk before any new question starts
                continue
            rec = _answer_with_quota_pause(agent, q["question"], qid)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
            print(f"[{i}/{len(qs)}] {rec['qid']} {rec['status']:13s} {rec['latency_ms']:6d}ms "
                  f"{rec['input_tokens'] + rec['output_tokens']:6d}tok  {json.dumps(rec['answer'], ensure_ascii=False)[:90]}",
                  flush=True)
    print(f"done: {len(qs)} questions in {time.time() - t0:.1f}s -> {out}")
