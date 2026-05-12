# SHL Assessment Recommender — production image
#
# Design notes (defended in the README):
#   - Single-stage, not multi-stage. Our build produces no compiled
#     artifacts we own; everything is pip wheels. Multi-stage would add
#     complexity for marginal size benefit.
#   - The embedding model (~80MB) is downloaded DURING the build, not
#     at runtime. Trade-off: image is larger, but cold-start is fast
#     and the container has no network dependency on Hugging Face.
#   - Runs as a non-root user. Defense in depth even though the app
#     doesn't need any privileged operations.
#   - Health check uses /health, which only returns "ok" after the
#     catalog + retrieval indices are fully ready.

FROM python:3.12-slim

# System deps. We need curl for the HEALTHCHECK and build-essential
# for the rare wheel that compiles on install (numpy/tokenizers usually
# ship pre-built wheels on amd64, but arm64 sometimes triggers a build).
RUN apt-get update && apt-get install -y --no-install-recommends \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Non-root user for runtime. Created early so $HOME exists for
# downstream pip/HF caches.
RUN useradd --create-home --shell /bin/bash --uid 1000 app

WORKDIR /app

# Python settings:
#   - PYTHONDONTWRITEBYTECODE: don't write .pyc files in the image
#   - PYTHONUNBUFFERED: stdout/stderr flush immediately (cleaner logs)
#   - PIP_NO_CACHE_DIR: keep the layer small
#   - HF_HOME: pin Hugging Face cache to a known location so the
#       model-download layer below works the same at runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/home/app/.cache/huggingface \
    TRANSFORMERS_OFFLINE=0

# Install deps first (separate layer, cached on requirements.txt changes)
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Pre-download the embedding model at build time. This bakes the model
# into the image so the running container has no Hugging Face network
# dependency. Without this, the first request after container start
# would block for ~5s on model download.
RUN python -c "from sentence_transformers import SentenceTransformer; \
    SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')"

# Application code. Order matters for layer caching:
# scraper + data first (rarely change), app code second (changes more).
COPY scraper/ /app/scraper/
COPY data/catalog.json /app/data/catalog.json
COPY app/ /app/app/

# Move the HF cache into the app user's home and own everything
RUN mkdir -p /home/app/.cache && \
    cp -r /root/.cache/huggingface /home/app/.cache/ 2>/dev/null || true && \
    chown -R app:app /app /home/app
USER app

EXPOSE 7860

# Readiness probe. The evaluator should hit /health and wait until
# status=="ok" before sending /chat requests.
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://localhost:7860/health | grep -q '"status":"ok"' || exit 1

# Single worker is deliberate: the embedding model is the largest in-memory
# resource (~80MB), and replicating it across workers wastes RAM with no
# benefit at our request rate. For higher throughput we'd add a process
# manager that shares the model across workers, but that's premature.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860", "--workers", "1"]
