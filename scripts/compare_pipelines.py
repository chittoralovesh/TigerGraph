"""Compare the three pipelines on the public questions (same LLM, same graph, same scorer).

    PIPELINE=rag      ./run.sh questions_public.jsonl baselines/answers_public_rag.jsonl
    PIPELINE=graphrag ./run.sh questions_public.jsonl baselines/answers_public_graphrag.jsonl
    python scripts/compare_pipelines.py   -> baselines/comparison.json
"""
import json
import statistics as st
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLD = ROOT / "hackathon-resources-round2" / "questions_public.jsonl"
RUNS = {"rag": ROOT / "baselines/answers_public_rag.jsonl",
        "graphrag": ROOT / "baselines/answers_public_graphrag.jsonl",
        "agentic_graphrag": ROOT / "answers_public.jsonl"}
PRICE_IN, PRICE_OUT = 2.00, 12.00   # USD per 1M tokens (gemini-3.1-pro-preview list price)


def score(path: Path) -> dict:
    out = subprocess.run([sys.executable, str(ROOT / "scripts/evaluate_public.py"), str(path), str(GOLD)],
                         capture_output=True, text=True, encoding="utf-8").stdout.strip().splitlines()[-1]
    return eval(out)  # the scorer prints a Python dict literal  # noqa: S307


def main() -> None:
    res = {}
    for name, path in RUNS.items():
        rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
        tok = [r["input_tokens"] + r["output_tokens"] for r in rows]
        lat = [r["latency_ms"] / 1000 for r in rows]
        s = score(path)
        res[name] = {
            "questions": len(rows),
            "accuracy_pct": s["accuracy_pct"],
            "status_accuracy_pct": s["status_accuracy_pct"],
            "citation_recall_avg": s["citation_recall_avg"],
            "citation_precision_avg": s["citation_precision_avg"],
            "tokens_per_query_avg": round(st.mean(tok), 1),
            "latency_s_avg": round(st.mean(lat), 2),
            "latency_s_p50": round(st.median(lat), 2),
            "llm_calls_per_query_avg": round(st.mean(sum("input_tokens" in s for s in r["trace"]) for r in rows), 2),
            "tigergraph_queries_per_query_avg": round(st.mean(sum(bool(s.get("tigergraph")) for s in r["trace"]) for r in rows), 2),
            "cost_usd_total": round(sum(r["input_tokens"] for r in rows) * PRICE_IN / 1e6
                                    + sum(r["output_tokens"] for r in rows) * PRICE_OUT / 1e6, 4),
        }
    out = ROOT / "baselines/comparison.json"
    out.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
