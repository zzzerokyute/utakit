# syntax=docker/dockerfile:1

FROM ghcr.io/astral-sh/uv:latest AS uv-bin

# ---------------------------------------------------------------------------
# CPU target (linux/amd64, linux/arm64)
# ---------------------------------------------------------------------------
FROM python:3.14-slim AS cpu

ARG TARGETARCH

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UTAKIT_DATA_DIR=/data \
    HF_HOME=/cache/huggingface \
    TORCH_HOME=/cache/torch \
    XDG_CACHE_HOME=/cache \
    PATH="/app/.venv/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    ffmpeg \
    tar \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv-bin /uv /uvx /usr/local/bin/

RUN set -eux; \
    case "${TARGETARCH}" in \
      amd64) arch_pat="linux-x86_64" ;; \
      arm64) arch_pat="linux-arm64" ;; \
      *) echo "Unsupported TARGETARCH: ${TARGETARCH}" >&2; exit 1 ;; \
    esac; \
    url="$(curl -fsSL https://api.github.com/repos/CrispStrobe/CrispASR/releases/latest \
      | python3 -c "import json,sys; rel=json.load(sys.stdin); assets=[a['browser_download_url'] for a in rel.get('assets',[]) if '${arch_pat}' in a['name'] and a['name'].endswith('.tar.gz') and 'cuda' not in a['name'].lower() and 'hip' not in a['name'].lower()]; print(assets[0] if assets else '')")"; \
    test -n "${url}"; \
    mkdir -p /tmp/crispasr; \
    curl -fsSL "${url}" | tar -xz -C /tmp/crispasr; \
    bin_path="$(find /tmp/crispasr -type f -name crispasr | head -n 1)"; \
    test -n "${bin_path}"; \
    install -m 0755 "${bin_path}" /usr/local/bin/crispasr; \
    rm -rf /tmp/crispasr

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN uv sync --frozen --no-dev --extra server && \
    if [ "${TARGETARCH}" = "amd64" ]; then \
      uv pip install --no-cache --index-url https://download.pytorch.org/whl/cpu --reinstall-package torch --reinstall-package torchaudio torch torchaudio; \
    fi

RUN mkdir -p /data /cache
VOLUME ["/data", "/cache"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

ENTRYPOINT ["utakit"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]

# ---------------------------------------------------------------------------
# NVIDIA CUDA target (linux/amd64)
# ---------------------------------------------------------------------------
FROM nvidia/cuda:12.6.3-cudnn-runtime-ubuntu24.04 AS cuda

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy \
    UTAKIT_DATA_DIR=/data \
    HF_HOME=/cache/huggingface \
    TORCH_HOME=/cache/torch \
    XDG_CACHE_HOME=/cache \
    PATH="/app/.venv/bin:${PATH}"

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    ffmpeg \
    python3 \
    tar \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv-bin /uv /uvx /usr/local/bin/

RUN set -eux; \
    url="$(curl -fsSL https://api.github.com/repos/CrispStrobe/CrispASR/releases/latest \
      | python3 -c "import json,sys; rel=json.load(sys.stdin); assets=rel.get('assets',[]); cuda=[a['browser_download_url'] for a in assets if 'linux' in a['name'].lower() and 'cuda' in a['name'].lower() and a['name'].endswith('.tar.gz')]; cpu=[a['browser_download_url'] for a in assets if 'linux-x86_64' in a['name'] and a['name'].endswith('.tar.gz') and 'hip' not in a['name'].lower()]; print((cuda or cpu)[0] if (cuda or cpu) else '')")"; \
    test -n "${url}"; \
    mkdir -p /tmp/crispasr; \
    curl -fsSL "${url}" | tar -xz -C /tmp/crispasr; \
    bin_path="$(find /tmp/crispasr -type f -name crispasr | head -n 1)"; \
    test -n "${bin_path}"; \
    install -m 0755 "${bin_path}" /usr/local/bin/crispasr; \
    rm -rf /tmp/crispasr

WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN uv python install 3.14 && uv sync --frozen --no-dev --extra server

RUN mkdir -p /data /cache
VOLUME ["/data", "/cache"]
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

ENTRYPOINT ["utakit"]
CMD ["serve", "--host", "0.0.0.0", "--port", "8000"]
