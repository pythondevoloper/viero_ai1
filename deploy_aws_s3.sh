#!/usr/bin/env bash
set -euo pipefail

# AWS S3 Static Hosting Deploy (Firebase Auth + Firestore bilan ishlaydi)
BUCKET_NAME="${1:-viero-ai-web-bucket}"
AWS_REGION="${AWS_REGION:-us-east-1}"

aws s3 mb "s3://${BUCKET_NAME}" --region "${AWS_REGION}" 2>/dev/null || true
aws s3api put-public-access-block --bucket "${BUCKET_NAME}" \
  --public-access-block-configuration \
  'BlockPublicAcls=false,IgnorePublicAcls=false,BlockPublicPolicy=false,RestrictPublicBuckets=false' \
  2>/dev/null || echo "OGOHLANTIRISH: S3 account-level public access block ni tekshiring."
aws s3 cp viero_ai_studio.html "s3://${BUCKET_NAME}/index.html" --content-type "text/html; charset=utf-8"
aws s3 cp privacy.html "s3://${BUCKET_NAME}/privacy.html" --content-type "text/html; charset=utf-8"
aws s3 website "s3://${BUCKET_NAME}" --index-document index.html --error-document index.html
aws s3api put-bucket-policy --bucket "${BUCKET_NAME}" --policy "{
  \"Version\": \"2012-10-17\",
  \"Statement\": [{
    \"Sid\": \"PublicReadGetObject\",
    \"Effect\": \"Allow\",
    \"Principal\": \"*\",
    \"Action\": \"s3:GetObject\",
    \"Resource\": \"arn:aws:s3:::${BUCKET_NAME}/*\"
  }]
}"

echo "Tayyor! S3 URL: http://${BUCKET_NAME}.s3-website-${AWS_REGION}.amazonaws.com"
echo "HTTPS uchun CloudFront distribution ni S3 website endpointiga ulang."
