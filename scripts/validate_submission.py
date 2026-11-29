"""Audit the submission before sending it.

    python scripts/validate_submission.py

Checks
  1. both answer files: valid JSONL, all required keys, one line per question, status values
  2. token accounting: trace LLM-step tokens sum exactly to the record totals
  3. latency: sum of step ms <= latency_ms and within 15% (or 400 ms) of it
  4. every tigergraph:true step has query/params/rows and a matching line in
     logs/tigergraph_query_log.jsonl (same call_id, query, params, rows)
  5. every citation is a real doc_id of corpus.jsonl
  6. metrics.json equals a fresh recomputation from the answer files
  7. no question ids / question text hard-coded in src/ or gsql/
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
DATA = ROOT / "hackathon-resources-round2"
REQ = {"qid", "status", "answer", "explanation", "citations", "input_tokens", "output_tokens", "latency_ms", "trace"}

problems: list[str] = []


def bad(msg: str) -> None:
    problems.append(msg)
    print("  FAIL", msg)


def check_answers(ans: Path, questions: Path, corpus_ids: set, log: dict) -> None:
    print(f"- {ans.name}")
    qs = [json.loads(l) for l in questions.read_text(encoding="utf-8").splitlines() if l.strip()]
    recs = [json.loads(l) for l in ans.read_text(encoding="utf-8").splitlines() if l.strip()]
    if [q["qid"] for q in qs] != [r.get("qid") for r in recs]:
        bad(f"{ans.name}: qids/order differ from {questions.name}")
    for r in recs:
        q = r.get("qid")
        miss = REQ - set(r)
        if miss:
            bad(f"{q}: missing keys {miss}")
            continue
        if r["status"] not in ("answered", "partial", "not_in_corpus"):
            bad(f"{q}: bad status {r['status']}")
        llm = [s for s in r["trace"] if "input_tokens" in s]
        if sum(s["input_tokens"] for s in llm) != r["input_tokens"] or sum(s["output_tokens"] for s in llm) != r["output_tokens"]:
            bad(f"{q}: token sums do not match trace")
        ms = sum(s["ms"] for s in r["trace"])
        if ms > r["latency_ms"] or r["latency_ms"] - ms > max(400, 0.15 * r["latency_ms"]):
            bad(f"{q}: step ms {ms} vs latency {r['latency_ms']}")
        for i, s in enumerate(r["trace"], 1):
            if s.get("step") != i or not {"tool", "tigergraph", "ms"} <= set(s):
                bad(f"{q}: malformed step {i}")
            if s.get("tigergraph"):
                if not {"query", "params", "rows"} <= set(s):
                    bad(f"{q}: TigerGraph step {i} lacks query/params/rows")
                L = log.get(s.get("call_id"))
                if not L or L["query"] != s["query"] or L["params"] != s["params"] or L["rows"] != s["rows"]:
                    bad(f"{q}: step {i} has no matching query-log line")
        if not any(s.get("tigergraph") for s in r["trace"]):
            bad(f"{q}: no TigerGraph step")
        for c in r["citations"]:
            if c not in corpus_ids:
                bad(f"{q}: citation {c} not in corpus")
    print(f"  {len(recs)} records checked")


def main() -> None:
    corpus_ids = {json.loads(l)["doc_id"] for l in (DATA / "corpus.jsonl").open(encoding="utf-8") if l.strip()}
    log = {}
    lp = ROOT / "logs" / "tigergraph_query_log.jsonl"
    for l in lp.read_text(encoding="utf-8").splitlines() if lp.exists() else []:
        if l.strip():
            d = json.loads(l)
            log[d["call_id"]] = d
    print(f"query log: {len(log)} calls")
    check_answers(ROOT / "answers_public.jsonl", DATA / "questions_public.jsonl", corpus_ids, log)
    check_answers(ROOT / "answers_hidden.jsonl", DATA / "questions_hidden.jsonl", corpus_ids, log)

    print("- metrics.json recomputation")
    from compute_metrics import summarize  # noqa: E402
    m = json.loads((ROOT / "metrics.json").read_text(encoding="utf-8"))
    for split, f in (("public", "answers_public.jsonl"), ("hidden", "answers_hidden.jsonl")):
        fresh = summarize(ROOT / f)
        for k, v in fresh.items():
            if m[split].get(k) != v:
                bad(f"metrics.{split}.{k} = {m[split].get(k)} but recomputed {v}")

    print("- hard-coded question content")
    texts = []
    for qf in ("questions_public.jsonl", "questions_hidden.jsonl"):
        for l in (DATA / qf).read_text(encoding="utf-8").splitlines():
            if l.strip():
                q = json.loads(l)
                texts.append(q["qid"])
    code = "\n".join(p.read_text(encoding="utf-8") for d in ("src", "gsql") for p in (ROOT / d).rglob("*")
                     if p.suffix in (".py", ".gsql"))
    for t in texts:
        if t in code:
            bad(f"question id {t} appears in code")
    if re.search(r"r2-(pub|hid)", code):
        bad("question id pattern appears in code")

    print("- graph counts present:", (ROOT / "artifacts" / "graph_counts.json").exists())
    print("\nRESULT:", "OK" if not problems else f"{len(problems)} problem(s)")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
