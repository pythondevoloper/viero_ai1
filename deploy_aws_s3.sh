#!/usr/bin/env bash
set -euo pipefail

# AWS S3 Static Hosting Deploy (Firebase Auth + Firestore bilan ishlaydi)
BUCKET_NAME="${1:-viero-ai-web-bucket}"
AWS_REGION="${AWS_REGION:-us-east-1}"

aws s3 mb "s3://${BUCKET_NAME}" --region "${AWS_REGION}" 2>/dev/null || true
aws s3 cp viero_ai_studio.html "s3://${BUCKET_NAME}/index.html" --content-type "text/html; charset=utf-8"
aws s3 cp privacy.html "s3://${BUCKET_NAME}/privacy.html" --content-type "text/html; charset=utf-8"
aws s3 website "s3://${BUCKET_NAME}" --index-document index.html --error-document index.html

echo "Tayyor! S3 URL: http://${BUCKET_NAME}.s3-website-${AWS_REGION}.amazonaws.com"
