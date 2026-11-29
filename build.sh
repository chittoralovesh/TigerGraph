#!/usr/bin/env bash
# One-command build: start TigerGraph, create schema, load corpus, install queries, write graph counts.
#   ./build.sh corpus.jsonl
set -euo pipefail
cd "$(dirname "$0")"
CORPUS="${1:?usage: ./build.sh corpus.jsonl}"
[ -f "$CORPUS" ] || { [ -f "hackathon-resources-round2/$CORPUS" ] && CORPUS="hackathon-resources-round2/$CORPUS"; }
source scripts/env.sh
if [ "${TG_SKIP_DOCKER:-0}" != "1" ]; then
  docker compose up -d   # admin.py then waits until the GSQL server answers
fi
"$PY" -m tgrag.graph.admin build "$CORPUS"
