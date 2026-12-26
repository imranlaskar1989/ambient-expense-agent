#!/usr/bin/env bash
set -euo pipefail

# Deploys the unified Expense Approval App (Login + Employee Form + Manager Dashboard
# + In-Process ADK Workflow) to Google Cloud Run (Starter Tier friendly, zero Agent Runtime).

PROJECT_ID="${GOOGLE_CLOUD_PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${GOOGLE_CLOUD_LOCATION:-asia-south1}"
SERVICE_NAME="${SERVICE_NAME:-expense-approval-app}"
GOOGLE_OAUTH_CLIENT_ID="${GOOGLE_OAUTH_CLIENT_ID:-}"
MANAGER_EMAILS="${MANAGER_EMAILS:-}"
EMPLOYEE_EMAILS="${EMPLOYEE_EMAILS:-}"
SESSION_SECRET="${SESSION_SECRET:-}"

if [[ -z "${PROJECT_ID}" ]]; then
  echo "Error: GOOGLE_CLOUD_PROJECT is not set." >&2
  exit 1
fi

if [[ -z "${GOOGLE_OAUTH_CLIENT_ID}" || -z "${SESSION_SECRET}" ]]; then
  echo "Error: Set GOOGLE_OAUTH_CLIENT_ID and SESSION_SECRET before deploying." >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

echo "Deploying unified ${SERVICE_NAME} to Cloud Run (project=${PROJECT_ID}, region=${REGION})..."
gcloud run deploy "${SERVICE_NAME}" \
  --source "${ROOT_DIR}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --allow-unauthenticated \
  --set-env-vars "GOOGLE_OAUTH_CLIENT_ID=${GOOGLE_OAUTH_CLIENT_ID},MANAGER_EMAILS=${MANAGER_EMAILS},EMPLOYEE_EMAILS=${EMPLOYEE_EMAILS},SESSION_SECRET=${SESSION_SECRET},COOKIE_SECURE=true,AUTO_APPROVE_THRESHOLD=2000"
