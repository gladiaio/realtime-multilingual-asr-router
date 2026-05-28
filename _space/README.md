---
title: Realtime Multilingual ASR Router
emoji: 🎙️
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Real-time multilingual ASR with code-switching
---

# Realtime Multilingual ASR Router

Live demo of the [Realtime Multilingual ASR Router](https://github.com/gladiaio/realtime_multilingual_asr_router): streaming transcription with language routing across Kroko Zipformer models.

## Try it

1. Open the Space URL and wait until the container is **Running** (first load after sleep can take a minute while models load into RAM).
2. Check **Languages** is populated (loaded from `GET /languages`).
3. Adjust **VAD silence duration** and **language switch confidence threshold** (per-session; sent on WebSocket `start`).
4. **Microphone**: allow browser mic access → **Start Recording**.
5. **File**: upload audio → **Start File Transcription** (streams at real-time pace).

Transcripts appear as `lang: text` with partial and final lines.

## Kroko languages in this Space

All community Kroko languages are baked into the image at **build** time:

`de`, `en`, `es`, `fr`, `it`, `iw`, `nl`, `pt`, `sv`, `tr`, `ru` (chunk size **64**; `sv` only ships 64).

A **demo WAV** (~1 min 30 s multilingual) is preloaded on the UI for listen + transcribe.

To reduce RAM use, rebuild with fewer languages — see `DEPLOY.md` in the source repo (`_space/Dockerfile` `ARG KROKO_LANGUAGES`).

## Hardware

Defaults to **CPU Basic** (free: 2 vCPU, 16 GB RAM). Preloading every ASR model uses most of that RAM; if the Space OOMs on startup, trim `KROKO_LANGUAGES` in the Dockerfile and rebuild.

## Source

Application code lives in the main repository; this Space repo contains only `_space/` deployment files plus a synced `app/` tree at build time (no application git history inside the image).
