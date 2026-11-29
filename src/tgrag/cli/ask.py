"""./ask.sh "question"  - answer one question live and show the full trace."""
import json
import sys

from ..agent.agent import Agent
from ..graph.client import TigerGraphClient


def main() -> None:
    q = " ".join(sys.argv[1:]).strip()
    if not q:
        raise SystemExit('usage: ask.sh "your question"')
    rec = Agent(TigerGraphClient(run_id="ask")).answer(q, "ask")
    print("\nQUESTION :", q)
    print("STATUS   :", rec["status"])
    print("ANSWER   :", json.dumps(rec["answer"], ensure_ascii=False, indent=1))
    print("WHY      :", rec["explanation"])
    print("CITATIONS:", ", ".join(rec["citations"]) or "-")
    print(f"COST     : {rec['input_tokens']} in / {rec['output_tokens']} out tokens, {rec['latency_ms']} ms")
    print("\nTRACE")
    for s in rec["trace"]:
        if s["tigergraph"]:
            print(f"  {s['step']:>2}. [TigerGraph] {s['tool']:15s} {s['query']}({json.dumps(s['params'], ensure_ascii=False)[:110]}) -> {s['rows']} rows, {s['ms']} ms")
        else:
            tok = f"{s.get('input_tokens', 0)}+{s.get('output_tokens', 0)} tok, " if "input_tokens" in s else ""
            print(f"  {s['step']:>2}. [{'LLM' if tok else 'code'}]       {s['tool']:15s} {tok}{s['ms']} ms")
    if "--json" in sys.argv:
        print(json.dumps(rec, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
