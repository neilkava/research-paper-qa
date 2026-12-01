#!/usr/bin/env bash
# Run an arxiv-rag CLI command inside the API container on EC2 (via SSM).
#   ./scripts/aws/remote.sh ingest --ids-file /app/data/eval/seed_ids.txt
#   ./scripts/aws/remote.sh ingest --query 'cat:cs.CL AND abs:"retrieval augmented"' --max-results 100
#   ./scripts/aws/remote.sh eval-build -n 100
#   ./scripts/aws/remote.sh eval
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/aws/config.sh

IID=$(instance_id)
[ -n "$IID" ] || { echo "no instance; run setup.sh first" >&2; exit 1; }
ARGS=$(printf '%q ' "$@")
ssm_run "$IID" "cd /opt/rag && docker compose --env-file .env exec -T api arxiv-rag $ARGS"
