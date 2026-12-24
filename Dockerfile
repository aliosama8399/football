# ══════════════════════════════════════════════════════════════════════════
# Football Analysis API — Unified Cloud (GPU=0) & Local CUDA (GPU=1) Build
#
# - Cloider / Cloud Run / Azure / AWS (default ARG GPU=0):
#     Slim CPU image (< 5 GB), respects injected ${PORT:-8001}, sets
#     FOOTBALL_EMBED_DEVICE=cpu and DISABLE_VISION_BOOTSTRAP=1 so startup
#     never downloads heavy CUDA/CV wheels or overflows 4-5 GB limits.
# - Local GPU Docker Compose (docker-compose.yml passes args: GPU: "1"):
#     Swaps in CUDA torch cu126, onnxruntime-gpu, genai-cuda, and headless CV.
# ══════════════════════════════════════════════════════════════════════════

FROM python:3.12-slim

ARG GPU=0

ENV PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.hf_cache \
    VIRTUAL_ENV=/app/.venv \
    PATH="/app/.venv/bin:$PATH" \
    UV_LINK_MODE=copy \
    UV_COMPILE_BYTECODE=1 \
    UV_HTTP_TIMEOUT=600 \
    UV_HTTP_RETRIES=10 \
    PORT=8001 \
    FOOTBALL_EMBED_DEVICE=cpu \
    DISABLE_VISION_BOOTSTRAP=1 \
    LD_LIBRARY_PATH=/app/.venv/lib/python3.12/site-packages/nvidia/cudnn/lib:/app/.venv/lib/python3.12/site-packages/nvidia/cublas/lib:/app/.venv/lib/python3.12/site-packages/nvidia/cufft/lib:/app/.venv/lib/python3.12/site-packages/nvidia/curand/lib:/app/.venv/lib/python3.12/site-packages/nvidia/nvjitlink/lib

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

WORKDIR /app

RUN if [ "$GPU" = "1" ]; then \
        apt-get update && apt-get install -y --no-install-recommends \
            libgomp1 libgl1 libglib2.0-0 ffmpeg curl tini ca-certificates; \
    else \
        apt-get update && apt-get install -y --no-install-recommends \
            libgomp1 curl tini ca-certificates; \
    fi && rm -rf /var/lib/apt/lists/*

# ── Layer 1: base dependency set (CPU-only torch via pyproject.toml index) ──
COPY pyproject.toml uv.lock* ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-install-project

# ── Layer 2: Optional CUDA torch + torchvision swap (GPU=1 only, ~2.5 GB) ───
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$GPU" = "1" ]; then \
        uv pip install --python /app/.venv/bin/python "torch==2.13.0" "torchvision==0.28.0" \
            --index-url https://download.pytorch.org/whl/cu126 --reinstall-package torch; \
    else \
        echo "[BUILD] GPU=0: keeping slim CPU torch wheel for Cloud/Cloider (<5 GB)."; \
    fi

# ── Layer 3: Optional GPU inference wheels (GPU=1 only) ─────────────────────
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$GPU" = "1" ]; then \
        uv pip install --python /app/.venv/bin/python "onnxruntime-gpu==1.26.0" && \
        uv pip install --python /app/.venv/bin/python "onnxruntime-genai-cuda==0.14.1"; \
    else \
        uv pip install --python /app/.venv/bin/python "langfuse>=3.0.0"; \
    fi

# ── Layer 3b: Optional Headless Tactical CV wheels (GPU=1 only) ─────────────
RUN --mount=type=cache,target=/root/.cache/uv \
    if [ "$GPU" = "1" ]; then \
        uv pip install --python /app/.venv/bin/python \
            "opencv-python-headless>=4.10.0" "imageio-ffmpeg>=0.5.1" \
            "supervision>=0.25.0" "polars>=0.20.0" "lap>=0.5.12" "py-cpuinfo" \
            "ultralytics-thop>=2.2.4" "seaborn" "langfuse>=3.0.0" && \
        uv pip install --python /app/.venv/bin/python --no-deps "ultralytics>=8.3.0"; \
    fi

# ── Layer 4: Build verification ─────────────────────────────────────────────
RUN if [ "$GPU" = "1" ]; then \
        /app/.venv/bin/python -c "import onnxruntime as o; p=o.get_available_providers(); \
            print('ORT providers:', p); assert 'CUDAExecutionProvider' in p, 'FATAL: onnxruntime-gpu not active'" && \
        /app/.venv/bin/python -c "import torch, torchvision, cv2, supervision, ultralytics; print('torch:', torch.__version__, 'cv2:', cv2.__version__); \
            assert 'cu126' in torch.__version__, 'FATAL: torch is not the CUDA build'"; \
    else \
        /app/.venv/bin/python -c "import fastapi, torch, langfuse; print('[OK] Cloud CPU build ready: torch=', torch.__version__)"; \
    fi

# ── Application code (videos, weights & artifacts excluded via .dockerignore)
COPY . .
RUN sed -i 's/\r$//' /app/entrypoint.sh && chmod +x /app/entrypoint.sh

EXPOSE 8001

HEALTHCHECK --interval=30s --timeout=5s --start-period=240s --retries=3 \
    CMD curl -fsS "http://localhost:${PORT:-8001}/api/v1/health" || exit 1

ENTRYPOINT ["/usr/bin/tini", "--", "/app/entrypoint.sh"]
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8001}"]
