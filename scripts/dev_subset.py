"""Dev helper: run the agent on a subset of public questions and score them.

    python scripts/dev_subset.py 1 5 20 41      (question numbers)   or   all
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from tgrag.agent.agent import Agent  # noqa: E402
from tgrag.graph.client import TigerGraphClient  # noqa: E402
from evaluate_public import score_one  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
qs = [json.loads(l) for l in (ROOT / "hackathon-resources-round2/questions_public.jsonl").read_text(encoding="utf-8").splitlines() if l]
sel = qs if sys.argv[1:] == ["all"] else [qs[int(i) - 1] for i in sys.argv[1:]]
agent = Agent(TigerGraphClient(log_path=ROOT / "logs/dev/dev_queries.jsonl", run_id="dev"))
out = open(ROOT / "logs/dev/dev_answers.jsonl", "a", encoding="utf-8")
tot = 0
for q in sel:
    r = agent.answer(q["question"], q["qid"])
    out.write(json.dumps(r, ensure_ascii=False) + "\n"); out.flush()
    s = score_one(q, r)
    tot += s["score"]
    tools = [x["tool"] for x in r["trace"] if x["tigergraph"]]
    print(f"\n[{q['qid']}] score={s['score']} status={r['status']} (gold {q['status']}) tok={r['input_tokens']}+{r['output_tokens']} {r['latency_ms']}ms tools={tools}")
    print("  Q:", q["question"])
    print("  A:", json.dumps(r["answer"], ensure_ascii=False)[:400])
    print("  G:", json.dumps(q["answer"], ensure_ascii=False)[:400])
    print("  E:", r["explanation"][:300], "| cites", r["citations"][:8], "gold", q["gold_doc_ids"][:8])
print(f"\nmean score {tot / len(sel):.3f} over {len(sel)}")
