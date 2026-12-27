#!/usr/bin/env bash
set -euo pipefail

# Deploys the unified Expense Approval App (Login + Employee Form + Manager Dashboard
# + In-Process ADK Workflow) to Google Cloud Run on the free Starter Tier:
#   - Uses Firestore Native mode for claims, shrunken receipt photos (< 1 MB),
#     and waiting ADK approvals (FirestoreSessionService) — no Cloud Storage or
#     paid Vertex AI Agent Runtime needed.

PROJECT_ID="${GOOGLE_CLOUD_PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${GOOGLE_CLOUD_LOCATION:-asia-south1}"
SERVICE_NAME="${SERVICE_NAME:-expense-approval-app}"
GOOGLE_OAUTH_CLIENT_ID="${GOOGLE_OAUTH_CLIENT_ID:-}"
MANAGER_EMAILS="${MANAGER_EMAILS:-}"
EMPLOYEE_EMAILS="${EMPLOYEE_EMAILS:-}"
SESSION_SECRET="${SESSION_SECRET:-}"
GEMINI_API_KEY="${GEMINI_API_KEY:-}"
AUTO_APPROVE_THRESHOLD="${AUTO_APPROVE_THRESHOLD:-2000}"
EXPENSE_STORE_BACKEND="${EXPENSE_STORE_BACKEND:-firestore}"

if [[ -z "${PROJECT_ID}" ]]; then
  echo "Error: GOOGLE_CLOUD_PROJECT is not set." >&2
  exit 1
fi

if [[ -z "${GOOGLE_OAUTH_CLIENT_ID}" ]]; then
  echo "Error: Set GOOGLE_OAUTH_CLIENT_ID before deploying." >&2
  exit 1
fi

if [[ -z "${SESSION_SECRET}" ]]; then
  echo "Error: Set SESSION_SECRET (at least 32 random characters) before deploying." >&2
  exit 1
fi

if [[ "${SESSION_SECRET}" == *"replace-with"* || "${#SESSION_SECRET}" -lt 32 ]]; then
  echo "Error: SESSION_SECRET must be a real random string of at least 32 characters (not the sample text from .env.example)." >&2
  exit 1
fi

if [[ -z "${GEMINI_API_KEY}" ]]; then
  echo "Warning: GEMINI_API_KEY is not set; high-value claims will be sent to managers marked 'not reviewed by AI'." >&2
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Write a temporary YAML env-vars file so comma-separated MANAGER_EMAILS and
# EMPLOYEE_EMAILS (with multiple emails) and special characters in secrets are
# passed safely without breaking gcloud's comma delimiter.
ENV_FILE="$(mktemp "${TMPDIR:-/tmp}/expense-env.XXXXXX.yaml")"
chmod 600 "${ENV_FILE}"
trap 'rm -f "${ENV_FILE}"' EXIT

yaml_single_quote() {
  local val="$1"
  val="${val//\'/\'\'}"
  printf "'%s'" "${val}"
}

{
  printf 'GOOGLE_CLOUD_PROJECT: %s\n' "$(yaml_single_quote "${PROJECT_ID}")"
  printf 'GOOGLE_OAUTH_CLIENT_ID: %s\n' "$(yaml_single_quote "${GOOGLE_OAUTH_CLIENT_ID}")"
  printf 'MANAGER_EMAILS: %s\n' "$(yaml_single_quote "${MANAGER_EMAILS}")"
  printf 'EMPLOYEE_EMAILS: %s\n' "$(yaml_single_quote "${EMPLOYEE_EMAILS}")"
  printf 'SESSION_SECRET: %s\n' "$(yaml_single_quote "${SESSION_SECRET}")"
  printf 'COOKIE_SECURE: %s\n' "$(yaml_single_quote "true")"
  printf 'AUTO_APPROVE_THRESHOLD: %s\n' "$(yaml_single_quote "${AUTO_APPROVE_THRESHOLD}")"
  printf 'EXPENSE_STORE_BACKEND: %s\n' "$(yaml_single_quote "${EXPENSE_STORE_BACKEND}")"
  if [[ -n "${GEMINI_API_KEY}" ]]; then
    printf 'GEMINI_API_KEY: %s\n' "$(yaml_single_quote "${GEMINI_API_KEY}")"
  fi
} > "${ENV_FILE}"

echo "Deploying unified ${SERVICE_NAME} to Cloud Run (project=${PROJECT_ID}, region=${REGION}, backend=${EXPENSE_STORE_BACKEND})..."
# --max-instances 1: the checks for "sent twice at the same moment" live in the
# memory of one running copy of the app. It also puts a ceiling on the cost.
gcloud run deploy "${SERVICE_NAME}" \
  --source "${ROOT_DIR}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --max-instances 1 \
  --allow-unauthenticated \
  --env-vars-file "${ENV_FILE}"
