#!/bin/bash
# EC2 bootstrap (Amazon Linux 2023). Placeholders __X__ are filled in by setup.sh.
set -euxo pipefail
exec > >(tee /var/log/rag-bootstrap.log) 2>&1

REGION="__AWS_REGION__"
REGISTRY="__ECR_REGISTRY__"
API_IMAGE="__ECR_URI__:latest"
BUCKET="__S3_BUCKET__"
SSM_PREFIX="__SSM_PREFIX__"

dnf install -y docker
systemctl enable --now docker

# docker compose v2 plugin (not packaged in AL2023)
mkdir -p /usr/local/lib/docker/cli-plugins
curl -fsSL "https://github.com/docker/compose/releases/latest/download/docker-compose-linux-$(uname -m)" \
  -o /usr/local/lib/docker/cli-plugins/docker-compose
chmod +x /usr/local/lib/docker/cli-plugins/docker-compose

mkdir -p /opt/rag/pgdata /opt/rag/eval
chown 10001:10001 /opt/rag/eval  # uid of the 'app' user in the image
param() { aws ssm get-parameter --region "$REGION" --with-decryption --name "$SSM_PREFIX/$1" \
            --query Parameter.Value --output text 2>/dev/null || true; }

umask 077
cat > /opt/rag/.env <<EOF
AWS_REGION=$REGION
API_IMAGE=$API_IMAGE
POSTGRES_PASSWORD=$(param POSTGRES_PASSWORD)
S3_BUCKET=$BUCKET
S3_PREFIX=papers/
LLM_PROVIDER=$(param LLM_PROVIDER)
LLM_MODEL=$(param LLM_MODEL)
ANTHROPIC_API_KEY=$(param ANTHROPIC_API_KEY)
OPENAI_API_KEY=$(param OPENAI_API_KEY)
ADMIN_API_KEY=$(param ADMIN_API_KEY)
EOF

aws s3 cp "s3://$BUCKET/deploy/docker-compose.prod.yml" /opt/rag/docker-compose.yml
aws ecr get-login-password --region "$REGION" | docker login --username AWS --password-stdin "$REGISTRY"

cd /opt/rag
docker compose --env-file /opt/rag/.env pull
docker compose --env-file /opt/rag/.env up -d
