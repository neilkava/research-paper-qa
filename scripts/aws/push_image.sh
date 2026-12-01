#!/usr/bin/env bash
# Build the API image for the instance architecture and push it to ECR (tagged :<git sha> and :latest).
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/aws/config.sh

aws ecr describe-repositories --region "$AWS_REGION" --repository-names "$ECR_REPO" >/dev/null 2>&1 ||
  aws ecr create-repository --region "$AWS_REGION" --repository-name "$ECR_REPO" \
    --image-scanning-configuration scanOnPush=true >/dev/null

aws ecr get-login-password --region "$AWS_REGION" |
  docker login --username AWS --password-stdin "$ECR_REGISTRY"

docker buildx build --platform "$PLATFORM" \
  -t "$ECR_URI:$IMAGE_TAG" -t "$ECR_URI:latest" --push .
echo "pushed $ECR_URI:$IMAGE_TAG (+ :latest)"
