#!/usr/bin/env bash
# One-time setup: make _space/ its own git repo pointing at Hugging Face (not GitHub).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

if [[ $# -lt 1 ]]; then
  echo "Usage: $0 <hf-user>/<space-name>"
  echo "Example: $0 BrunoHays/realtime-multilingual-asr-router"
  echo ""
  echo "Creates https://huggingface.co/spaces/<hf-user>/<space-name> as origin."
  echo "Create the Space on huggingface.co first (Docker SDK, empty repo)."
  exit 1
fi

SPACE_SLUG="$1"
HF_REMOTE="https://huggingface.co/spaces/${SPACE_SLUG}"

"${SCRIPT_DIR}/sync_app.sh"

if [[ -d .git ]]; then
  CURRENT="$(git remote get-url origin 2>/dev/null || true)"
  if [[ "${CURRENT}" == *"github.com"* ]]; then
    echo "ERROR: origin points at GitHub (${CURRENT})"
    echo "Remove it: git remote remove origin"
    echo "Then re-run this script."
    exit 1
  fi
  echo "Git repo already exists. origin=$(git remote get-url origin 2>/dev/null || echo '(none)')"
else
  git init -b main
  git add README.md Dockerfile requirements.txt .dockerignore app/
  git commit -m "Initial Space: Docker demo with Kroko languages"
  echo "Initialized new git repo in ${SCRIPT_DIR}"
fi

if git remote get-url origin &>/dev/null; then
  git remote set-url origin "${HF_REMOTE}"
else
  git remote add origin "${HF_REMOTE}"
fi

echo ""
echo "Ready. HF remote: ${HF_REMOTE}"
echo "Push with:"
echo "  cd ${SCRIPT_DIR}"
echo "  git push -u origin main"
echo ""
echo "Use a Hugging Face token with write access (git credential or:"
echo "  git remote set-url origin https://<USER>:<TOKEN>@huggingface.co/spaces/${SPACE_SLUG})"
