#!/usr/bin/env bash
# Copy application files into _space/app/ for the HF Space Docker build.
# Excludes .git and other artifacts — plain files only.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
DEST="${SCRIPT_DIR}/app"

echo "Syncing from ${REPO_ROOT} -> ${DEST}"

rm -rf "${DEST}"
mkdir -p "${DEST}/scripts"

rsync -a --delete \
  --exclude '.git' \
  --exclude '__pycache__' \
  --exclude '*.pyc' \
  --exclude '.pytest_cache' \
  --exclude '.ruff_cache' \
  "${REPO_ROOT}/src/" \
  "${DEST}/src/"

rsync -a --delete \
  --exclude '.git' \
  "${REPO_ROOT}/frontend/" \
  "${DEST}/frontend/"

# Space-specific UI (demo sample + run-demo flow) overlays the main frontend.
if [[ -d "${SCRIPT_DIR}/frontend" ]]; then
  rsync -a \
    "${SCRIPT_DIR}/frontend/" \
    "${DEST}/frontend/"
fi

rsync -a \
  "${REPO_ROOT}/scripts/download_models.py" \
  "${DEST}/scripts/download_models.py"

chmod +x "${SCRIPT_DIR}/sync_app.sh"

echo "Done. Staged layout:"
find "${DEST}" -type f | head -20
echo "..."
echo "Total files: $(find "${DEST}" -type f | wc -l | tr -d ' ')"
