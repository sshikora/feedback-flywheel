#!/usr/bin/env bash
# One-time setup for the scheduled cycle on Modal (docs/decisions/0024):
#
#   1. An AWS IAM user, flywheel-reader, whose only permission is to scan the
#      translation app's comparisons table.
#   2. A new access key for it, written straight into the flywheel-reader Modal
#      secret. It is never printed, and any older key is deleted first.
#   3. The flywheel-cycle Modal secret, from TOGETHER_API_KEY and ANTHROPIC_API_KEY
#      in your shell.
#
# Run it from the repository root with the AWS credentials the app's deploy scripts
# use. APP_NAME and AWS_REGION default to the app's. Safe to re-run: it replaces
# the reader's key and both secrets.
set -euo pipefail

APP_NAME="${APP_NAME:-ai-translation}"
AWS_REGION="${AWS_REGION:-us-east-1}"
TABLE="${APP_NAME}-comparisons"
READER=flywheel-reader
: "${TOGETHER_API_KEY:?TOGETHER_API_KEY is not set in this shell}"
: "${ANTHROPIC_API_KEY:?ANTHROPIC_API_KEY is not set in this shell}"

ACCOUNT=$(aws sts get-caller-identity --query Account --output text)
TABLE_ARN=$(aws dynamodb describe-table --table-name "$TABLE" --region "$AWS_REGION" \
  --query Table.TableArn --output text)
echo "▶ AWS account $ACCOUNT, table $TABLE_ARN"

if aws iam get-user --user-name "$READER" > /dev/null 2>&1; then
  echo "  $READER exists"
else
  aws iam create-user --user-name "$READER" > /dev/null
  echo "  created $READER"
fi
aws iam put-user-policy --user-name "$READER" --policy-name scan-comparisons \
  --policy-document "{
    \"Version\": \"2012-10-17\",
    \"Statement\": [{
      \"Effect\": \"Allow\",
      \"Action\": \"dynamodb:Scan\",
      \"Resource\": \"$TABLE_ARN\"
    }]
  }"
echo "  $READER may only scan $TABLE"

for old in $(aws iam list-access-keys --user-name "$READER" \
  --query 'AccessKeyMetadata[].AccessKeyId' --output text); do
  aws iam delete-access-key --user-name "$READER" --access-key-id "$old"
  echo "  deleted an older key"
done

umask 077
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
aws iam create-access-key --user-name "$READER" --output json > "$scratch/key.json"
python3 - "$scratch" "$AWS_REGION" "$TABLE" <<'PY'
import json
import os
import sys

scratch, region, table = sys.argv[1:]
key = json.load(open(f"{scratch}/key.json"))["AccessKey"]
reader = {
    "AWS_ACCESS_KEY_ID": key["AccessKeyId"],
    "AWS_SECRET_ACCESS_KEY": key["SecretAccessKey"],
    "AWS_REGION": region,
    "COMPARISONS_TABLE": table,
}
cycle = {name: os.environ[name] for name in ("TOGETHER_API_KEY", "ANTHROPIC_API_KEY")}
json.dump(reader, open(f"{scratch}/reader.json", "w"))
json.dump(cycle, open(f"{scratch}/cycle.json", "w"))
PY
uv run --quiet modal secret create "$READER" --from-json "$scratch/reader.json" --force > /dev/null
uv run --quiet modal secret create flywheel-cycle --from-json "$scratch/cycle.json" --force > /dev/null
echo "✓ Modal secrets flywheel-reader and flywheel-cycle are set; no key was printed"
