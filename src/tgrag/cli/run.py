"""./run.sh questions.jsonl answers.jsonl"""
import sys
import time
from pathlib import Path

from ..agent.agent import answer_file


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: run.sh <questions.jsonl> <answers.jsonl>")
    q, out = Path(sys.argv[1]), Path(sys.argv[2])
    run_id = f"{q.stem}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}"
    answer_file(q, out, run_id)


if __name__ == "__main__":
    main()
