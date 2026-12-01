#!/usr/bin/env bash
# Shared settings for the AWS scripts. Override any of these via environment variables.
set -euo pipefail

export PROJECT="${PROJECT:-research-paper-qa}"
export AWS_REGION="${AWS_REGION:-us-east-1}"
export AWS_PAGER=""

ACCOUNT_ID="${ACCOUNT_ID:-$(aws sts get-caller-identity --query Account --output text)}"
export ACCOUNT_ID

# Graviton (arm64) by default: cheaper, and builds natively on Apple-silicon Macs.
# For x86 use INSTANCE_TYPE=t3.large PLATFORM=linux/amd64.
export INSTANCE_TYPE="${INSTANCE_TYPE:-t4g.large}"
export PLATFORM="${PLATFORM:-linux/arm64}"
case "$PLATFORM" in
  linux/arm64) AMI_ARCH=arm64 ;;
  linux/amd64) AMI_ARCH=x86_64 ;;
  *) echo "unsupported PLATFORM=$PLATFORM" >&2; exit 1 ;;
esac
export AMI_PARAM="/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-${AMI_ARCH}"
export ROOT_VOLUME_GB="${ROOT_VOLUME_GB:-40}"

export ECR_REPO="${ECR_REPO:-$PROJECT}"
export ECR_REGISTRY="${ACCOUNT_ID}.dkr.ecr.${AWS_REGION}.amazonaws.com"
export ECR_URI="${ECR_REGISTRY}/${ECR_REPO}"
export IMAGE_TAG="${IMAGE_TAG:-$(git rev-parse --short HEAD 2>/dev/null || date +%Y%m%d%H%M%S)}"

export S3_BUCKET="${S3_BUCKET:-${PROJECT}-${ACCOUNT_ID}-${AWS_REGION}}"
export SSM_PREFIX="/${PROJECT}"
export ROLE_NAME="${PROJECT}-ec2"
export SG_NAME="${PROJECT}-sg"
export INSTANCE_NAME="${PROJECT}-api"
# Who may reach the API on port 80. Defaults to your current public IP only.
export ALLOWED_CIDR="${ALLOWED_CIDR:-$(curl -fsS https://checkip.amazonaws.com | tr -d '\n')/32}"
export KEY_NAME="${KEY_NAME:-}"  # optional EC2 key pair for SSH; SSM Session Manager works without it

instance_id() {
  aws ec2 describe-instances --region "$AWS_REGION" \
    --filters "Name=tag:Name,Values=$INSTANCE_NAME" "Name=instance-state-name,Values=pending,running,stopping,stopped" \
    --query 'Reservations[0].Instances[0].InstanceId' --output text | sed 's/^None$//'
}

# Run a shell script on the instance via SSM and stream its output.
ssm_run() {
  local iid="$1" script="$2" cmd_id status
  cmd_id=$(aws ssm send-command --region "$AWS_REGION" --instance-ids "$iid" \
    --document-name AWS-RunShellScript --comment "$PROJECT" \
    --parameters "$(python3 -c 'import json,sys; print(json.dumps({"commands": [sys.argv[1]], "executionTimeout": ["3600"]}))' "$script")" \
    --query 'Command.CommandId' --output text)
  echo "SSM command $cmd_id on $iid ..."
  while true; do
    status=$(aws ssm get-command-invocation --region "$AWS_REGION" --command-id "$cmd_id" \
      --instance-id "$iid" --query Status --output text 2>/dev/null || echo Pending)
    case "$status" in Pending|InProgress|Delayed) sleep 3 ;; *) break ;; esac
  done
  aws ssm get-command-invocation --region "$AWS_REGION" --command-id "$cmd_id" --instance-id "$iid" \
    --query '[StandardOutputContent,StandardErrorContent]' --output text
  [ "$status" = "Success" ] || { echo "SSM command finished with status $status" >&2; return 1; }
}
