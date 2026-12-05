#!/usr/bin/env bash
# ./run.sh questions.jsonl answers.jsonl
# PIPELINE=rag|graphrag ./run.sh ...   runs a comparison pipeline instead of the agent (default: agentic)
set -euo pipefail
cd "$(dirname "$0")"
Q="${1:?usage: ./run.sh questions.jsonl answers.jsonl}"; OUT="${2:?answers path}"
[ -f "$Q" ] || { [ -f "hackathon-resources-round2/$Q" ] && Q="hackathon-resources-round2/$Q"; }
source scripts/env.sh
"$PY" -m tgrag.cli.run "$Q" "$OUT"
