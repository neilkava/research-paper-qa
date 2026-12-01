#!/usr/bin/env bash
# Build + push a new image, then roll the instance onto it via SSM.
#   ./scripts/aws/deploy.sh            # build, push, restart
#   SKIP_BUILD=1 ./scripts/aws/deploy.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/aws/config.sh

[ "${SKIP_BUILD:-0}" = 1 ] || scripts/aws/push_image.sh
aws s3 cp docker-compose.prod.yml "s3://$S3_BUCKET/deploy/docker-compose.prod.yml" --region "$AWS_REGION" >/dev/null

IID=$(instance_id)
[ -n "$IID" ] || { echo "no instance named $INSTANCE_NAME; run setup.sh first" >&2; exit 1; }

ssm_run "$IID" "set -e
cd /opt/rag
aws s3 cp s3://$S3_BUCKET/deploy/docker-compose.prod.yml docker-compose.yml
aws ecr get-login-password --region $AWS_REGION | docker login --username AWS --password-stdin $ECR_REGISTRY
docker compose --env-file .env pull api
docker compose --env-file .env up -d
docker image prune -f
for i in \$(seq 1 40); do curl -fsS localhost/health && exit 0; sleep 3; done
echo 'health check failed' >&2; docker compose logs --tail 50 api; exit 1"
