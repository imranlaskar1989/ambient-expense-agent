#!/usr/bin/env bash
set -euo pipefail

# Deploys the Manager Dashboard to Cloud Run and grants its runtime service account
# Vertex AI / Agent Runtime permissions (`roles/aiplatform.user`) to query sessions
# and resume paused Agent Runtime workflows.

PROJECT_ID="${GOOGLE_CLOUD_PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${GOOGLE_CLOUD_LOCATION:-us-east1}"
SERVICE_NAME="${SERVICE_NAME:-expense-manager-dashboard}"
AGENT_RUNTIME_ID="${AGENT_RUNTIME_ID:-}"

if [[ -z "${PROJECT_ID}" ]]; then
  echo "Error: GOOGLE_CLOUD_PROJECT is not set." >&2
  exit 1
fi

if [[ -z "${AGENT_RUNTIME_ID}" ]]; then
  echo "Error: AGENT_RUNTIME_ID is not set (e.g. projects/${PROJECT_ID}/locations/${REGION}/reasoningEngines/<ID>)." >&2
  exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "Deploying ${SERVICE_NAME} to Cloud Run (project=${PROJECT_ID}, region=${REGION})..."
gcloud run deploy "${SERVICE_NAME}" \
  --source "${SCRIPT_DIR}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --allow-unauthenticated \
  --set-env-vars "GOOGLE_CLOUD_PROJECT=${PROJECT_ID},GOOGLE_CLOUD_LOCATION=${REGION},AGENT_RUNTIME_ID=${AGENT_RUNTIME_ID}"

# Resolve the Cloud Run service's runtime service account (falls back to default compute SA).
RUNTIME_SA="$(gcloud run services describe "${SERVICE_NAME}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --format 'value(spec.template.spec.serviceAccountName)')"

if [[ -z "${RUNTIME_SA}" ]]; then
  PROJECT_NUMBER="$(gcloud projects describe "${PROJECT_ID}" --format 'value(projectNumber)')"
  RUNTIME_SA="${PROJECT_NUMBER}-compute@developer.gserviceaccount.com"
fi

echo "Granting roles/aiplatform.user to runtime service account: ${RUNTIME_SA}"
gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
  --member "serviceAccount:${RUNTIME_SA}" \
  --role "roles/aiplatform.user" \
  --condition=None >/dev/null

DASHBOARD_URL="$(gcloud run services describe "${SERVICE_NAME}" \
  --project "${PROJECT_ID}" \
  --region "${REGION}" \
  --format 'value(status.url)')"

echo ""
echo "Deployment complete!"
echo "Dashboard URL: ${DASHBOARD_URL}"
