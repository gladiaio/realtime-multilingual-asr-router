# Deploying this folder to Hugging Face Spaces

This directory is the **Hugging Face Space project root** (uploaded via `hf` CLI or git). It is **not** the GitHub monorepo.

## Recommended: `hf` CLI (no separate git remote)

From the monorepo root (requires [HF CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) and `hf auth login`):

```bash
./_space/deploy_hf.sh
# or: ./_space/deploy_hf.sh BrunoHays/realtime-multilingual-asr-router "commit message"
```

This runs `sync_app.sh`, creates the Space if missing (`docker`, `cpu-basic`), and `hf upload`s files to the Hub. **No `_space/.git` needed.**

Live Space: https://huggingface.co/spaces/BrunoHays/realtime-multilingual-asr-router

```bash
hf spaces info BrunoHays/realtime-multilingual-asr-router
hf spaces logs BrunoHays/realtime-multilingual-asr-router --type build
hf spaces logs BrunoHays/realtime-multilingual-asr-router --type run
```

First Docker build downloads all Kroko models (~1.5 GB) and can take **30–60+ minutes**.

## Alternative: git in `_space/`

## Why `git push` goes to GitHub

If you run `git status` or `git push` from `_space/` and see `github.com/gladiaio/realtime_multilingual_asr_router`, that is expected **until you create a second repo here**:

| Location | Git root | `origin` should be |
|----------|----------|-------------------|
| Monorepo (`language_routing_poc/`) | project root | `github.com/.../realtime_multilingual_asr_router` |
| Space (`_space/`) | `_space/` only | `huggingface.co/spaces/<user>/<name>` |

There is **no** `_space/.git` today, so `cd _space` still uses the parent repo’s GitHub remote.

Also, the monorepo `.gitignore` has `_*/`, so **`_space/` is not tracked on GitHub** at all. Deployment files live locally until you push them to HF.

## One-time: wire `_space/` to Hugging Face

1. On [huggingface.co/new-space](https://huggingface.co/new-space): **Docker** SDK, pick a name, create the Space (empty is fine).

2. From the monorepo root, sync app files and init the HF-only repo:

   ```bash
   ./_space/sync_app.sh
   ./_space/init_hf_repo.sh <your-hf-username>/<space-name>
   ```

3. Push **from `_space/` only**:

   ```bash
   cd _space
   git push -u origin main
   ```

   Authenticate with a [Hugging Face access token](https://huggingface.co/settings/tokens) (write). SSH also works if you use `git@hf.co:spaces/<user>/<name>.git` as `origin`.

4. Confirm on the Space page: **Build** runs, then **Container** shows uvicorn on port 7860.

### Verify you are on the HF repo

```bash
cd _space
git rev-parse --show-toplevel   # must end in .../_space
git remote -v                   # must be huggingface.co/spaces/... or git@hf.co:...
```

Must **not** show `github.com`.

## Updating the Space after code changes

```bash
# 1) From monorepo root — refresh staged copy
./_space/sync_app.sh

# 2) Commit and push the HF repo only
cd _space
git add app/ README.md Dockerfile requirements.txt .dockerignore
git commit -m "Sync app with main repo"
git push origin main
```

HF rebuilds the Docker image on push. Models are re-downloaded only if the Dockerfile / build args changed.

## Alternative: clone the Space elsewhere

If you prefer not to nest `.git` inside the monorepo:

```bash
git clone https://huggingface.co/spaces/<user>/<space-name> ~/hf-asr-space
cd ~/hf-asr-space
# copy _space contents (after sync_app.sh in monorepo)
rsync -a --delete \
  --exclude '.git' \
  /path/to/language_routing_poc/_space/ ./
git add -A && git commit -m "Update" && git push
```

## What gets pushed to HF

| Path | Purpose |
|------|---------|
| `README.md` | Space card + `sdk: docker`, `app_port: 7860` |
| `Dockerfile` | Image: deps → `COPY app/` → bake models → uvicorn |
| `requirements.txt` | Python runtime deps |
| `.dockerignore` | Excludes `.git`, `sync_app.sh`, `DEPLOY.md`, etc. |
| `app/` | **Generated** by `sync_app.sh` — **commit this on the HF repo** |

`app/` is listed in `_space/.gitignore` for documentation only; once `_space/.git` exists, that file applies to the **HF** repo — you **should** commit `app/` there (the init script adds it explicitly).

## Layout inside the container

```
/app/
  src/realtime_multilingual_asr_router/
  frontend/
  scripts/download_models.py
  models/                    # created at docker build
```

## Trim languages if RAM is tight

Edit `Dockerfile`:

```dockerfile
ARG KROKO_LANGUAGES="en fr es de"
```

Push to HF to rebuild.

## Cold start vs build

| Event | Downloads from Hub? | Loads into RAM? |
|-------|-------------------|-----------------|
| **Docker build** | Yes (`download_models.py`) | No |
| **Cold start** | No | Yes |
| **Warm** | No | Already loaded |

## WebSocket

Use `wss://<space>.hf.space/ws/transcribe` on HTTPS (handled by `frontend/app.js`).
