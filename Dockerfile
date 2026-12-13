# syntax=docker/dockerfile:1

FROM node:22-bookworm-slim AS frontend-builder
WORKDIR /build/apps/frontend
COPY apps/frontend/package.json apps/frontend/package-lock.json ./
RUN npm ci --ignore-scripts
COPY apps/frontend/ ./
RUN npm run build

FROM ghcr.io/astral-sh/uv:0.13.13 AS uv-bin

FROM python:3.12-slim-bookworm AS python-builder
WORKDIR /build

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PROJECT_ENVIRONMENT=/app/.venv

COPY --from=uv-bin /uv /uvx /bin/

COPY pyproject.toml uv.lock README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY src/ ./src/

RUN uv sync --locked --no-dev --no-editable \
    --no-install-package torch \
    --no-install-package nvidia-cublas \
    --no-install-package nvidia-cuda-cccl \
    --no-install-package nvidia-cuda-cupti \
    --no-install-package nvidia-cuda-nvrtc \
    --no-install-package nvidia-cuda-runtime \
    --no-install-package nvidia-cudnn-cu13 \
    --no-install-package nvidia-cufft \
    --no-install-package nvidia-cufile \
    --no-install-package nvidia-cusolver \
    --no-install-package nvidia-cusparse \
    --no-install-package nvidia-cusparselt-cu13 \
    --no-install-package nvidia-nccl-cu13 \
    --no-install-package nvidia-nvjitlink \
    --no-install-package nvidia-nvshmem-cu13 \
    --no-install-package nvidia-nvtx \
    --no-install-package triton \
    && uv pip install \
        --python /app/.venv/bin/python \
        --torch-backend cpu \
        torch==2.15.0 \
    && uv build \
        --wheel \
        --out-dir /tmp/leangraph-dist \
    && uv pip install \
        --python /app/.venv/bin/python \
        --no-deps \
        /tmp/leangraph-dist/*.whl

FROM python:3.12-slim-bookworm AS runtime
WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LEANGRAPH_APP_DIR=/data \
    HF_HOME=/cache/huggingface \
    HF_HUB_CACHE=/cache/huggingface/hub \
    HUGGINGFACE_HUB_CACHE=/cache/huggingface/hub \
    TRANSFORMERS_CACHE=/cache/huggingface/transformers \
    SENTENCE_TRANSFORMERS_HOME=/cache/sentence-transformers \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1

# Apply all currently available Debian security/runtime upgrades.
# This fixes the Scout-reported patchable HIGH CVEs in:
# - glibc
# - util-linux
# - zlib
# - PAM
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/*

COPY --from=python-builder /app/.venv /app/.venv

COPY pyproject.toml README.md LICENSE THIRD_PARTY_NOTICES.md ./
COPY src/ ./src/
COPY apps/__init__.py ./apps/__init__.py
COPY apps/backend/ ./apps/backend/
COPY --from=frontend-builder /build/apps/frontend/dist ./apps/frontend/dist
COPY docker-entrypoint.sh /usr/local/bin/docker-entrypoint.sh

RUN groupadd --system leangraph \
    && useradd \
        --system \
        --gid leangraph \
        --create-home \
        --home-dir /home/leangraph \
        leangraph \
    && mkdir -p /data /cache \
    && chmod 0555 /usr/local/bin/docker-entrypoint.sh \
    && chown -R leangraph:leangraph /data /cache /home/leangraph

ENV PATH=/app/.venv/bin:$PATH

USER leangraph

EXPOSE 8000

VOLUME ["/data", "/cache"]

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health', timeout=3).read()"

ENTRYPOINT ["/usr/local/bin/docker-entrypoint.sh"]

CMD []