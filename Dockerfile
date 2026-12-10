# Multi-stage build: `api` (ML stack, no Streamlit) and `ui` (Streamlit
# only, no torch) share a hardened base. The api stage is last so a bare
# `docker build .` still produces the API image as before.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/var/cache/huggingface \
    ACTIVE_NAMESPACE_FILE=/var/lib/agentic-rag/active_namespace.json

WORKDIR /app

COPY requirements-api.txt requirements-ui.txt ./

# Apply Debian security updates so the scanned image carries no fixed
# HIGH/CRITICAL OS vulnerabilities from the base layer. The pip/setuptools
# upgrade runs in each stage AFTER requirements install (requirements
# resolution can downgrade setuptools back to the base 70.3.0, which
# Trivy flags for CVE-2025-47273), and drops pip's vendored CycloneDX
# inventory, which scanners misreport as an outdated setuptools.
RUN apt-get update \
    && apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/*


FROM base AS ui

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --retries 5 --timeout 120 --upgrade pip \
    && python -m pip install --retries 5 --timeout 120 -r requirements-ui.txt \
    && python -m pip install --retries 5 --timeout 120 --upgrade \
        "setuptools>=78.1.1" "wheel>=0.46.2" "jaraco.context>=6.1.0" \
    && rm -f /usr/local/lib/python3.12/site-packages/pip/_vendor/bom.cdx.json

COPY src ./src

RUN groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /home/app --create-home app \
    && mkdir -p /var/lib/agentic-rag /var/cache/huggingface \
    && chown -R app:app /var/lib/agentic-rag /var/cache/huggingface /home/app

USER 10001:10001

EXPOSE 8501

HEALTHCHECK --interval=30s --timeout=3s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=2)"

CMD ["streamlit", "run", "src/agentic_rag_platform/ui.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]


FROM base AS api

# No torch: shipped embedding/reranker paths run on ONNX (see
# requirements-api.txt). The pip cache mount persists downloaded wheels
# across failed builds (unlike --no-cache-dir) on slow/flaky networks.
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --retries 5 --timeout 120 --upgrade pip \
    && python -m pip install --retries 5 --timeout 120 -r requirements-api.txt \
    && python -m pip install --retries 5 --timeout 120 --upgrade \
        "setuptools>=78.1.1" "wheel>=0.46.2" "jaraco.context>=6.1.0" \
    && rm -f /usr/local/lib/python3.12/site-packages/pip/_vendor/bom.cdx.json

COPY pyproject.toml README.md requirements.txt ./
COPY config ./config
COPY src ./src

RUN python -m pip install --no-cache-dir --no-deps . \
    && groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /home/app --create-home app \
    && mkdir -p /var/lib/agentic-rag /var/cache/huggingface \
    && chown -R app:app /var/lib/agentic-rag /var/cache/huggingface /home/app

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=30s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('API_PORT', '8000') + '/health', timeout=2)"

CMD ["agentic-rag-api"]
