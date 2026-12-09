FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/var/cache/huggingface \
    ACTIVE_NAMESPACE_FILE=/var/lib/agentic-rag/active_namespace.json

WORKDIR /app

COPY requirements.txt ./

# Torch in its own layer so a transient requirements/network failure does
# not force a re-download of the large CPU wheel on retry. The pip cache
# mount persists downloaded wheels across failed builds (unlike
# --no-cache-dir), which matters on slow/flaky networks.
RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --retries 5 --timeout 120 --upgrade pip \
    && python -m pip install --retries 5 --timeout 120 \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch==2.15.0+cpu"

RUN --mount=type=cache,target=/root/.cache/pip \
    python -m pip install --retries 5 --timeout 120 -r requirements.txt

# Apply Debian security updates and patched build-time packages so the
# scanned image carries no fixed HIGH/CRITICAL vulnerabilities from the
# base layer (openssl, setuptools, wheel, jaraco.context CVEs).
# Also drop pip's vendored CycloneDX inventory: scanners import it as
# installed packages and report a false-positive setuptools 70.3.0
# (CVE-2025-47273) even though the installed setuptools is patched.
RUN --mount=type=cache,target=/root/.cache/pip \
    apt-get update \
    && apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip install --retries 5 --timeout 120 --upgrade \
        "setuptools>=78.1.1" "wheel>=0.46.2" "jaraco.context>=6.1.0" \
    && rm -f /usr/local/lib/python3.12/site-packages/pip/_vendor/bom.cdx.json

COPY pyproject.toml README.md ./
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
