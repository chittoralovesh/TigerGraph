#!/usr/bin/env bash
# Tag the commit that produced answers_public.jsonl / answers_hidden.jsonl.
set -euo pipefail
cd "$(dirname "$0")/.."
git tag -a round2-submission -m "Round 2 final submission"
echo "created tag round2-submission at $(git rev-parse --short HEAD); push with: git push origin round2-submission"
