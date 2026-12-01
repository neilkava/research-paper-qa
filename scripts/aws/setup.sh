#!/usr/bin/env bash
# One-time (idempotent) provisioning: ECR repo, S3 bucket, SSM secrets, IAM role,
# security group, and an EC2 instance that runs the stack with docker compose.
#
#   export ANTHROPIC_API_KEY=sk-ant-...      # stored in SSM as a SecureString
#   ./scripts/aws/push_image.sh              # image must exist before the instance boots
#   ./scripts/aws/setup.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/aws/config.sh

echo "== account $ACCOUNT_ID, region $AWS_REGION, bucket $S3_BUCKET, image $ECR_URI"

# ---------------------------------------------------------------- ECR
aws ecr describe-repositories --region "$AWS_REGION" --repository-names "$ECR_REPO" >/dev/null 2>&1 ||
  aws ecr create-repository --region "$AWS_REGION" --repository-name "$ECR_REPO" \
    --image-scanning-configuration scanOnPush=true >/dev/null
aws ecr put-lifecycle-policy --region "$AWS_REGION" --repository-name "$ECR_REPO" --lifecycle-policy-text \
  '{"rules":[{"rulePriority":1,"description":"keep last 10","selection":{"tagStatus":"any","countType":"imageCountMoreThan","countNumber":10},"action":{"type":"expire"}}]}' >/dev/null
echo "ECR ok"

# ---------------------------------------------------------------- S3 (raw PDFs + deploy files)
if ! aws s3api head-bucket --bucket "$S3_BUCKET" 2>/dev/null; then
  if [ "$AWS_REGION" = "us-east-1" ]; then
    aws s3api create-bucket --bucket "$S3_BUCKET" --region "$AWS_REGION" >/dev/null
  else
    aws s3api create-bucket --bucket "$S3_BUCKET" --region "$AWS_REGION" \
      --create-bucket-configuration LocationConstraint="$AWS_REGION" >/dev/null
  fi
fi
aws s3api put-public-access-block --bucket "$S3_BUCKET" --public-access-block-configuration \
  BlockPublicAcls=true,IgnorePublicAcls=true,BlockPublicPolicy=true,RestrictPublicBuckets=true
aws s3api put-bucket-encryption --bucket "$S3_BUCKET" --server-side-encryption-configuration \
  '{"Rules":[{"ApplyServerSideEncryptionByDefault":{"SSEAlgorithm":"AES256"}}]}'
aws s3 cp docker-compose.prod.yml "s3://$S3_BUCKET/deploy/docker-compose.prod.yml" --region "$AWS_REGION" >/dev/null
echo "S3 ok"

# ---------------------------------------------------------------- SSM parameters (secrets)
put_param() {  # name value type ; only creates if missing unless OVERWRITE=1
  local name="$SSM_PREFIX/$1"
  if [ "${OVERWRITE:-0}" = 1 ] || ! aws ssm get-parameter --region "$AWS_REGION" --name "$name" >/dev/null 2>&1; then
    aws ssm put-parameter --region "$AWS_REGION" --name "$name" --value "$2" --type "$3" --overwrite >/dev/null
    echo "  set $name"
  fi
}
put_param POSTGRES_PASSWORD "$(openssl rand -hex 24)" SecureString
put_param ADMIN_API_KEY "$(openssl rand -hex 24)" SecureString
put_param LLM_PROVIDER "${LLM_PROVIDER:-anthropic}" String
put_param LLM_MODEL "${LLM_MODEL:-claude-sonnet-5-5}" String
[ -n "${ANTHROPIC_API_KEY:-}" ] && put_param ANTHROPIC_API_KEY "$ANTHROPIC_API_KEY" SecureString
[ -n "${OPENAI_API_KEY:-}" ] && put_param OPENAI_API_KEY "$OPENAI_API_KEY" SecureString
echo "SSM ok"

# ---------------------------------------------------------------- IAM role for the instance
if ! aws iam get-role --role-name "$ROLE_NAME" >/dev/null 2>&1; then
  aws iam create-role --role-name "$ROLE_NAME" --assume-role-policy-document \
    '{"Version":"2012-10-17","Statement":[{"Effect":"Allow","Principal":{"Service":"ec2.amazonaws.com"},"Action":"sts:AssumeRole"}]}' >/dev/null
  # Lets deploy.sh run commands via SSM (no SSH keys or open port 22 needed)
  aws iam attach-role-policy --role-name "$ROLE_NAME" \
    --policy-arn arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore
fi
aws iam put-role-policy --role-name "$ROLE_NAME" --policy-name "$PROJECT-app" --policy-document "$(cat <<EOF
{
  "Version": "2012-10-17",
  "Statement": [
    {"Effect": "Allow", "Action": ["s3:GetObject", "s3:PutObject", "s3:ListBucket"],
     "Resource": ["arn:aws:s3:::$S3_BUCKET", "arn:aws:s3:::$S3_BUCKET/*"]},
    {"Effect": "Allow", "Action": ["ecr:GetAuthorizationToken"], "Resource": "*"},
    {"Effect": "Allow", "Action": ["ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer", "ecr:BatchCheckLayerAvailability"],
     "Resource": "arn:aws:ecr:$AWS_REGION:$ACCOUNT_ID:repository/$ECR_REPO"},
    {"Effect": "Allow", "Action": ["ssm:GetParameter", "ssm:GetParameters"],
     "Resource": "arn:aws:ssm:$AWS_REGION:$ACCOUNT_ID:parameter$SSM_PREFIX/*"},
    {"Effect": "Allow", "Action": ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents", "logs:DescribeLogStreams"],
     "Resource": "arn:aws:logs:$AWS_REGION:$ACCOUNT_ID:log-group:/$PROJECT/*"}
  ]
}
EOF
)"
if ! aws iam get-instance-profile --instance-profile-name "$ROLE_NAME" >/dev/null 2>&1; then
  aws iam create-instance-profile --instance-profile-name "$ROLE_NAME" >/dev/null
  aws iam add-role-to-instance-profile --instance-profile-name "$ROLE_NAME" --role-name "$ROLE_NAME"
  echo "waiting for instance profile to propagate..."; sleep 15
fi
echo "IAM ok"

# ---------------------------------------------------------------- Security group (default VPC)
VPC_ID=$(aws ec2 describe-vpcs --region "$AWS_REGION" --filters Name=isDefault,Values=true \
  --query 'Vpcs[0].VpcId' --output text)
SG_ID=$(aws ec2 describe-security-groups --region "$AWS_REGION" \
  --filters Name=group-name,Values="$SG_NAME" Name=vpc-id,Values="$VPC_ID" \
  --query 'SecurityGroups[0].GroupId' --output text | sed 's/^None$//')
if [ -z "$SG_ID" ]; then
  SG_ID=$(aws ec2 create-security-group --region "$AWS_REGION" --group-name "$SG_NAME" \
    --description "$PROJECT API" --vpc-id "$VPC_ID" --query GroupId --output text)
fi
aws ec2 authorize-security-group-ingress --region "$AWS_REGION" --group-id "$SG_ID" \
  --protocol tcp --port 80 --cidr "$ALLOWED_CIDR" >/dev/null 2>&1 || true
echo "SG ok ($SG_ID, port 80 from $ALLOWED_CIDR)"

# ---------------------------------------------------------------- EC2 instance
IID=$(instance_id)
if [ -z "$IID" ]; then
  AMI=$(aws ssm get-parameter --region "$AWS_REGION" --name "$AMI_PARAM" --query Parameter.Value --output text)
  USER_DATA=$(sed -e "s|__AWS_REGION__|$AWS_REGION|g" -e "s|__ECR_REGISTRY__|$ECR_REGISTRY|g" \
                  -e "s|__ECR_URI__|$ECR_URI|g" -e "s|__S3_BUCKET__|$S3_BUCKET|g" \
                  -e "s|__SSM_PREFIX__|$SSM_PREFIX|g" scripts/aws/user_data.sh)
  KEY_ARGS=(); [ -n "$KEY_NAME" ] && KEY_ARGS=(--key-name "$KEY_NAME")
  IID=$(aws ec2 run-instances --region "$AWS_REGION" --image-id "$AMI" --instance-type "$INSTANCE_TYPE" \
    --iam-instance-profile Name="$ROLE_NAME" --security-group-ids "$SG_ID" ${KEY_ARGS[@]+"${KEY_ARGS[@]}"} \
    --metadata-options HttpTokens=required,HttpPutResponseHopLimit=2 \
    --block-device-mappings "DeviceName=/dev/xvda,Ebs={VolumeSize=$ROOT_VOLUME_GB,VolumeType=gp3,Encrypted=true}" \
    --tag-specifications "ResourceType=instance,Tags=[{Key=Name,Value=$INSTANCE_NAME},{Key=Project,Value=$PROJECT}]" \
    --user-data "$USER_DATA" --query 'Instances[0].InstanceId' --output text)
  echo "launched $IID; waiting for it to run..."
  aws ec2 wait instance-running --region "$AWS_REGION" --instance-ids "$IID"
fi
IP=$(aws ec2 describe-instances --region "$AWS_REGION" --instance-ids "$IID" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)
echo
echo "Instance: $IID   http://$IP/   (bootstrap takes ~3-5 min; log: /var/log/rag-bootstrap.log)"
echo "Admin key: aws ssm get-parameter --with-decryption --name $SSM_PREFIX/ADMIN_API_KEY --query Parameter.Value --output text"
