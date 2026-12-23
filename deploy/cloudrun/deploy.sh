#!/usr/bin/env bash
# Build the demo image locally, push it to Artifact Registry, deploy to Cloud Run.
#
#   deploy/cloudrun/deploy.sh <gcp-project-id> <gemini-model> [region]
#
# One-time prerequisites (see README "Live demo"):
#   - gcloud CLI installed and logged in (`gcloud auth login`)
#   - the project has a billing account (Cloud Run requires one, even on the free tier)
#   - the Gemini key stored as a secret:
#       printf '%s' "$GEMINI_API_KEY" | gcloud secrets create gemini-api-key \
#           --project <gcp-project-id> --data-file=-
#
# Re-run the script to ship a new version; every step is idempotent.
#
# CI (.github/workflows/deploy.yml) sets SKIP_SETUP=1: the one-time setup steps
# (enable APIs, grant secret access, create the registry repo) need broader
# permissions than the GitHub deployer service account has, and are already done.
set -euo pipefail

project="${1:?usage: $0 <gcp-project-id> <gemini-model> [region]}"
model="${2:?usage: $0 <gcp-project-id> <gemini-model> [region]}"
region="${3:-us-central1}"
service="codebase-rag"
repo="crag"
secret="gemini-api-key"

repo_root="$(git -C "$(dirname "$0")" rev-parse --show-toplevel)"
tag="$(git -C "$repo_root" rev-parse --short HEAD)"
# Untracked files don't count: in CI the auth action drops a credentials file
# into the checkout (excluded from the image by .dockerignore).
if [ -n "$(git -C "$repo_root" status --porcelain --untracked-files=no)" ]; then
  tag="${tag}-dirty"
  echo "Note: working tree has uncommitted changes; they are included in this build."
fi
image="${region}-docker.pkg.dev/${project}/${repo}/${service}:${tag}"

gc() { gcloud --project "$project" --quiet "$@"; }

if [ "${SKIP_SETUP:-0}" != "1" ]; then
echo "==> Enabling APIs"
gc services enable run.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com

echo "==> Checking the Gemini key secret"
if ! gc secrets describe "$secret" >/dev/null 2>&1; then
  echo "Secret '$secret' not found. Create it first (see the header of this script)." >&2
  exit 1
fi
# Cloud Run runs as the project's default compute service account; let it read the key.
number="$(gc projects describe "$project" --format='value(projectNumber)')"
gc secrets add-iam-policy-binding "$secret" \
  --member "serviceAccount:${number}-compute@developer.gserviceaccount.com" \
  --role roles/secretmanager.secretAccessor >/dev/null

echo "==> Artifact Registry repo"
gc artifacts repositories describe "$repo" --location "$region" >/dev/null 2>&1 \
  || gc artifacts repositories create "$repo" --repository-format docker --location "$region"
fi

gcloud auth configure-docker "${region}-docker.pkg.dev" --quiet >/dev/null

echo "==> Building $image"
# --provenance=false: push a single image manifest, not an index with an
# attestation; the attestation's child manifest breaks the pruning below.
# DOCKER_BUILD_FLAGS lets CI add a registry build cache, so the slow embedding
# stage is reused across runs (needs a docker-container buildx builder).
# shellcheck disable=SC2086
docker buildx build --platform linux/amd64 --provenance=false ${DOCKER_BUILD_FLAGS:-} \
  -t "$image" --push "$repo_root"

# max-instances=1 caps the bill and keeps the in-memory /api/ask rate limit exact.
# min-instances=0 scales to zero when idle (cold start ~20-40 s on first visit).
echo "==> Deploying to Cloud Run"
gc run deploy "$service" \
  --image "$image" \
  --region "$region" \
  --allow-unauthenticated \
  --memory 1Gi \
  --cpu 1 \
  --cpu-boost \
  --min-instances 0 \
  --max-instances 1 \
  --set-env-vars "CRAG_LLM_MODEL=${model}" \
  --set-secrets "GEMINI_API_KEY=${secret}:latest"

# Keep only the newest images so registry storage stays small (each is ~1.7 GB).
echo "==> Pruning old images"
gc artifacts docker images list "${region}-docker.pkg.dev/${project}/${repo}/${service}" \
  --sort-by=~UPDATE_TIME --format='value(version)' \
  | tail -n +3 \
  | while read -r digest; do
      gc artifacts docker images delete \
        "${region}-docker.pkg.dev/${project}/${repo}/${service}@${digest}" --delete-tags \
        || echo "Warning: could not delete ${digest}; leaving it." >&2
    done

echo
gc run services describe "$service" --region "$region" --format='value(status.url)'
