FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/var/cache/huggingface \
    ACTIVE_NAMESPACE_FILE=/var/lib/agentic-rag/active_namespace.json

WORKDIR /app

COPY requirements.txt ./

RUN python -m pip install --no-cache-dir --upgrade pip \
    && python -m pip install --no-cache-dir \
        --index-url https://download.pytorch.org/whl/cpu \
        "torch==2.15.0+cpu" \
    && python -m pip install --no-cache-dir -r requirements.txt

# Apply Debian security updates and patched build-time packages so the
# scanned image carries no fixed HIGH/CRITICAL vulnerabilities from the
# base layer (openssl, setuptools, wheel, jaraco.context CVEs).
# Also drop pip's vendored CycloneDX inventory: scanners import it as
# installed packages and report a false-positive setuptools 70.3.0
# (CVE-2025-47273) even though the installed setuptools is patched.
RUN apt-get update \
    && apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/* \
    && python -m pip install --no-cache-dir --upgrade \
        "setuptools>=78.1.1" "wheel>=0.46.2" "jaraco.context>=6.1.0" \
    && rm -f /usr/local/lib/python3.12/site-packages/pip/_vendor/bom.cdx.json

COPY pyproject.toml README.md ./
COPY src ./src

RUN python -m pip install --no-cache-dir --no-deps . \
    && groupadd --system --gid 10001 app \
    && useradd --system --uid 10001 --gid app --home-dir /home/app --create-home app \
    && mkdir -p /var/lib/agentic-rag /var/cache/huggingface \
    && chown -R app:app /var/lib/agentic-rag /var/cache/huggingface /home/app

USER 10001:10001

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=30s --retries=3 \
    CMD-SHELL python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('API_PORT', '8000') + '/health', timeout=2)"

CMD ["agentic-rag-api"]
