#!/usr/bin/env bash
# Remove the EC2 instance, security group, IAM role/profile and SSM params.
# The S3 bucket (your PDFs) and ECR repo are kept unless you pass --all.
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/aws/config.sh

read -r -p "Tear down $PROJECT in $AWS_REGION (account $ACCOUNT_ID)? [y/N] " ok
[ "$ok" = y ] || exit 1

IID=$(instance_id)
if [ -n "$IID" ]; then
  aws ec2 terminate-instances --region "$AWS_REGION" --instance-ids "$IID" >/dev/null
  echo "terminating $IID..."; aws ec2 wait instance-terminated --region "$AWS_REGION" --instance-ids "$IID"
fi
SG_ID=$(aws ec2 describe-security-groups --region "$AWS_REGION" --filters Name=group-name,Values="$SG_NAME" \
  --query 'SecurityGroups[0].GroupId' --output text | sed 's/^None$//')
[ -n "$SG_ID" ] && aws ec2 delete-security-group --region "$AWS_REGION" --group-id "$SG_ID"

if aws iam get-instance-profile --instance-profile-name "$ROLE_NAME" >/dev/null 2>&1; then
  aws iam remove-role-from-instance-profile --instance-profile-name "$ROLE_NAME" --role-name "$ROLE_NAME" || true
  aws iam delete-instance-profile --instance-profile-name "$ROLE_NAME"
fi
if aws iam get-role --role-name "$ROLE_NAME" >/dev/null 2>&1; then
  aws iam delete-role-policy --role-name "$ROLE_NAME" --policy-name "$PROJECT-app" || true
  aws iam detach-role-policy --role-name "$ROLE_NAME" \
    --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore || true
  aws iam delete-role --role-name "$ROLE_NAME"
fi
for p in $(aws ssm get-parameters-by-path --region "$AWS_REGION" --path "$SSM_PREFIX" \
             --query 'Parameters[].Name' --output text); do
  aws ssm delete-parameter --region "$AWS_REGION" --name "$p"
done

if [ "${1:-}" = "--all" ]; then
  aws s3 rb "s3://$S3_BUCKET" --force
  aws ecr delete-repository --region "$AWS_REGION" --repository-name "$ECR_REPO" --force >/dev/null
  echo "deleted bucket and ECR repo"
fi
echo "done"
