"""Grade public answers against the gold answers with an LLM judge (meaning, not wording).

    python scripts/judge_public.py answers_public.jsonl hackathon-resources-round2/questions_public.jsonl

Complements scripts/evaluate_public.py (deterministic word/number matching, which is strict about
phrasing). This is an offline dev/evaluation tool: the agent never sees gold answers.
Each answer gets 1 (all gold facts, nothing contradicting), 0.5 (core fact right, some gold detail
missing) or 0 (wrong, contradicts gold, or wrong not_in_corpus decision). Grades are cached by
(qid, answer) in logs/dev/judge_cache.json so unchanged answers are not re-graded.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tgrag import config  # noqa: E402,F401  (loads .env)

JUDGE_MODEL = os.environ.get("JUDGE_MODEL", "gemini-3.1-pro-preview")
CACHE = ROOT / "logs/dev/judge_cache.json"

RUBRIC = """You grade a question-answering system against a gold answer. Judge meaning, not wording or format
(JSON vs prose, key names, ordering, extra correct context are all fine).
Score 1: every fact in the gold answer is present (names, numbers, years, the verdict, the key qualifier
such as provisional vs official or effective time) and nothing contradicts the gold.
Score 0.5: the core fact/verdict is right but some gold facts are missing, or a list misses/adds an item.
Score 0: the core fact/verdict is wrong or contradicts the gold, or the system answered when gold is
not_in_corpus (or said not_in_corpus when gold has an answer).
Also report whether the status matches (answered / partial / not_in_corpus).
Output JSON only: {"score": 1|0.5|0, "status_ok": true|false, "reason": "short"}"""


def main(answers: str, questions: str) -> None:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ.get("HACKATHON_GEMINI_API_KEY") or os.environ["GEMINI_API_KEY"])
    gold = {json.loads(l)["qid"]: json.loads(l) for l in Path(questions).read_text(encoding="utf-8").splitlines() if l}
    ans = [json.loads(l) for l in Path(answers).read_text(encoding="utf-8").splitlines() if l]
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    tot = st = 0.0
    for a in ans:
        g = gold[a["qid"]]
        key = hashlib.sha1(json.dumps([JUDGE_MODEL, a["qid"], a["status"], a["answer"]], ensure_ascii=False,
                                      sort_keys=True).encode()).hexdigest()
        if key not in cache:
            prompt = (f"Question: {g['question']}\nGold status: {g['status']}\nGold answer: "
                      f"{json.dumps(g['answer'], ensure_ascii=False)}\nGold note: {g.get('note', '')}\n\n"
                      f"System status: {a['status']}\nSystem answer: {json.dumps(a['answer'], ensure_ascii=False)}")
            r = client.models.generate_content(model=JUDGE_MODEL, contents=prompt, config=types.GenerateContentConfig(
                temperature=0, seed=7, system_instruction=RUBRIC, response_mime_type="application/json",
                max_output_tokens=3000))
            cache[key] = json.loads(r.text)
            CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=0), encoding="utf-8")
        v = cache[key]
        tot += float(v["score"])
        st += bool(v["status_ok"])
        flag = "" if float(v["score"]) == 1 and v["status_ok"] else "  <--"
        print(f"{a['qid']}  {float(v['score']):.1f}  status_ok={v['status_ok']}  {v['reason'][:150]}{flag}")
    n = len(ans)
    print(json.dumps({"judge_model": JUDGE_MODEL, "judged_accuracy_pct": round(100 * tot / n, 1),
                      "status_accuracy_pct": round(100 * st / n, 1), "questions": n}))


if __name__ == "__main__":
    main(*sys.argv[1:3])
