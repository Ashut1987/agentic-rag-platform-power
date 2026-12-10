#!/usr/bin/env bash
# Thin bash wrapper over the shared Python smoke client in
# agentic_rag_platform.deployment (same core as the .ps1 wrapper).
#
# Usage:
#   scripts/smoke-accelerator.sh --acme-email E --acme-password P \
#       --globex-email E --globex-password P [--base-url URL]
#       [--job-timeout-seconds N]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

PYTHON="${AGENTIC_RAG_PYTHON:-}"
if [ -z "$PYTHON" ]; then
  if [ -x "$REPO_ROOT/.venv/bin/python" ]; then
    PYTHON="$REPO_ROOT/.venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

exec "$PYTHON" -m agentic_rag_platform.deployment smoke "$@"
