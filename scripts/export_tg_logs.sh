#!/usr/bin/env bash
# Copy TigerGraph's own RESTPP/GSQL logs out of the container (complements logs/tigergraph_query_log.jsonl).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs/tigergraph_server
docker exec tg-agentic-r2 bash -lc 'cd /home/tigergraph/tigergraph/log && tar czf /tmp/tglogs.tgz restpp gsql 2>/dev/null || true'
docker cp tg-agentic-r2:/tmp/tglogs.tgz logs/tigergraph_server/tg_server_logs.tgz
echo "wrote logs/tigergraph_server/tg_server_logs.tgz"
