#!/usr/bin/env bash
# Thin bash wrapper over the shared Python deployment core
# (agentic_rag_platform.deployment) — the same core the PowerShell
# wrapper, the onboard CLI, and CI drive. Logic lives in exactly one
# place; this script only resolves a Python interpreter and forwards
# arguments.
#
# Usage:
#   scripts/start-accelerator.sh [--tenant-slug SLUG] [--build]
#                                [--skip-ingest] [--stake-file FILE]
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

ARGS=(-m agentic_rag_platform.deployment start-accelerator
      --env-file "$REPO_ROOT/.env"
      --tenant-slug "${TENANT_SLUG:-acme}")

while [ $# -gt 0 ]; do
  case "$1" in
    --build) ARGS+=(--build); shift ;;
    --skip-ingest) ARGS+=(--skip-ingest); shift ;;
    --tenant-slug) ARGS+=(--tenant-slug "$2"); shift 2 ;;
    --stake-file) ARGS+=(--stake-file "$2"); shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--tenant-slug SLUG] [--build] [--skip-ingest] [--stake-file FILE]"
      exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

exec "$PYTHON" "${ARGS[@]}"
