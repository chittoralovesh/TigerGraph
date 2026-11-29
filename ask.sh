#!/usr/bin/env bash
# ./ask.sh "Who won the women's 10 metre air rifle at the 2028 Summer Olympics?"
set -euo pipefail
cd "$(dirname "$0")"
source scripts/env.sh
"$PY" -m tgrag.cli.ask "$@"
