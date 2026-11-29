"""Compute metrics.json strictly from the two answer files (and the public answer key).

    python scripts/compute_metrics.py answers_public.jsonl answers_hidden.jsonl \
        hackathon-resources-round2/questions_public.jsonl metrics.json

Every number except public accuracy is a plain aggregate of per-question fields,
so anyone can recompute it from the answer files:
  tokens_per_question_avg = (input_tokens_total + output_tokens_total) / questions
  latency percentiles     = linear interpolation between closest ranks (numpy default)
  llm_calls               = trace steps that carry input_tokens
  tigergraph_queries      = trace steps with tigergraph == true
  total_run_time_s        = sum(latency_ms) / 1000
  cost_usd_total          = input_tokens_total * PRICE_IN/1e6 + output_tokens_total * PRICE_OUT/1e6
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tgrag import config  # noqa: E402
from evaluate_public import score_file  # noqa: E402


def pct(vals: list[float], p: float) -> float:
    v = sorted(vals)
    if not v:
        return 0.0
    k = (len(v) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(v) - 1)
    return round(v[f] + (v[c] - v[f]) * (k - f), 1)


def summarize(path: Path) -> dict:
    recs = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(recs)
    it = sum(r["input_tokens"] for r in recs)
    ot = sum(r["output_tokens"] for r in recs)
    lat = [r["latency_ms"] for r in recs]
    llm = sum(sum(1 for s in r["trace"] if "input_tokens" in s) for r in recs)
    tg = sum(sum(1 for s in r["trace"] if s.get("tigergraph")) for r in recs)
    steps = sum(len(r["trace"]) for r in recs)
    return {
        "questions": n,
        "not_in_corpus_answers": sum(1 for r in recs if r["status"] == "not_in_corpus"),
        "input_tokens_total": it,
        "output_tokens_total": ot,
        "tokens_per_question_avg": round((it + ot) / n, 1) if n else 0.0,
        "latency_ms_avg": round(sum(lat) / n, 1) if n else 0.0,
        "latency_ms_p50": pct(lat, 50),
        "latency_ms_p95": pct(lat, 95),
        "llm_calls_per_question_avg": round(llm / n, 2) if n else 0.0,
        "tigergraph_queries_per_question_avg": round(tg / n, 2) if n else 0.0,
        "trace_steps_per_question_avg": round(steps / n, 2) if n else 0.0,
        "answers_with_tigergraph_step": sum(1 for r in recs if any(s.get("tigergraph") for s in r["trace"])),
        "total_run_time_s": round(sum(lat) / 1000, 1),
        "cost_usd_total": round(it * config.PRICE_IN / 1e6 + ot * config.PRICE_OUT / 1e6, 4),
    }


def main() -> None:
    pub, hid, key, out = (Path(a) for a in sys.argv[1:5])
    m_pub = summarize(pub)
    score = score_file(pub, key)
    m_pub = {"questions": m_pub["questions"], "accuracy_pct": score["accuracy_pct"],
             "accuracy_method": score["method"], **{k: v for k, v in m_pub.items() if k != "questions"}}
    m_hid = summarize(hid)
    m_hid = {"questions": m_hid["questions"], "accuracy_pct": None, **{k: v for k, v in m_hid.items() if k != "questions"}}
    out.write_text(json.dumps({"public": m_pub, "hidden": m_hid}, indent=2), encoding="utf-8")
    print(json.dumps({"public": m_pub, "hidden": m_hid}, indent=2))


if __name__ == "__main__":
    main()
