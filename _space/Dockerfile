# Hugging Face Space (Docker SDK). Build context = this directory after `sync_app.sh`.
# Models are baked at image build time — not re-downloaded on cold start.
FROM python:3.11-slim-bookworm

# speechbrain @ git+… needs git during pip install
RUN apt-get update \
    && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Kroko community languages (trim via build-arg if 16 GB RAM is tight on CPU Basic)
ARG KROKO_CHUNK_SIZE=64
ARG KROKO_LANGUAGES="de en es fr it iw nl pt sv tr ru"

COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt \
    && apt-get purge -y git \
    && apt-get autoremove -y \
    && rm -rf /var/lib/apt/lists/*

# Application tree (plain COPY — no git history)
COPY app/src /app/src
COPY app/frontend /app/frontend
COPY app/scripts /app/scripts

ENV PYTHONPATH=/app/src \
    LR_MODELS_DIR=/app/models \
    LR_VAD_MODEL_PATH=/app/models/silero_vad/silero_vad.onnx \
    LR_ASR_MODELS_ROOT=/app/models/streaming_transducers \
    LR_LID_MODEL_PATH=/app/models/voxLingua107-ecapa-tdnn \
    LR_SAMPLE_RATE=16000 \
    LR_ASR_CHUNK_SIZE=64 \
    LR_VAD_SILENCE_DURATION=0.2 \
    LR_VAD_SPEECH_PAD_MS=100 \
    LR_ASR_FINAL_TAIL_SILENCE_SECONDS=1.5 \
    LR_ASR_TOKEN_DURATION_TOLERANCE=0.25 \
    LR_LANGUAGE_SWITCH_CONFIDENCE_THRESHOLD=0.95 \
    LR_PROGRESSIVE_WINDOWS='[1,2,3,5]' \
    LR_LOG_LEVEL=INFO

# Bake Silero VAD, all Kroko ASR langs, Russian Zipformer, and VoxLingua107 into the image
RUN python /app/scripts/download_models.py \
    --languages ${KROKO_LANGUAGES} \
    --chunk-size ${KROKO_CHUNK_SIZE}

EXPOSE 7860

# proxy-headers: HF terminates TLS in front of the container
CMD ["uvicorn", "realtime_multilingual_asr_router.main:app", "--host", "0.0.0.0", "--port", "7860", "--proxy-headers"]
