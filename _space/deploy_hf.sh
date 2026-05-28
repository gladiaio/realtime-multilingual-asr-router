#!/usr/bin/env bash
# Deploy _space/ to Hugging Face via `hf` CLI (no local git remote to HF required).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SPACE_ID="${1:-BrunoHays/realtime-multilingual-asr-router}"

"${SCRIPT_DIR}/sync_app.sh"

cd "${SCRIPT_DIR}"

if ! hf spaces info "${SPACE_ID}" &>/dev/null; then
  echo "Creating Space ${SPACE_ID} (Docker, cpu-basic)..."
  hf repos create "${SPACE_ID}" \
    --type space \
    --space-sdk docker \
    --flavor cpu-basic \
    --public \
    --exist-ok
fi

echo "Uploading to https://huggingface.co/spaces/${SPACE_ID} ..."
hf upload "${SPACE_ID}" . . \
  --repo-type space \
  --exclude "DEPLOY.md" \
  --exclude "init_hf_repo.sh" \
  --exclude "sync_app.sh" \
  --exclude "deploy_hf.sh" \
  --exclude ".git/**" \
  --commit-message "${2:-Update Space from monorepo}"

echo ""
echo "Space: https://huggingface.co/spaces/${SPACE_ID}"
echo "Build logs: hf spaces logs ${SPACE_ID} --build"
