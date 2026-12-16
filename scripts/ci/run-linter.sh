#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_PATH}"

FIX_MODE=false
for arg in "$@"; do
    case "${arg}" in
        --fix)
            FIX_MODE=true
            ;;
        *)
            echo "Usage: $0 [--fix]" >&2
            exit 2
            ;;
    esac
done

if [[ "${FIX_MODE}" == "true" ]]; then
    echo "==> Running ruff check --fix"
    uv run ruff check --fix .
    echo "==> Running ruff format"
    uv run ruff format .
else
    echo "==> Running ruff check"
    uv run ruff check .
    echo "==> Running ruff format --check"
    uv run ruff format --check .
fi

echo "==> Running basedpyright"
uv run basedpyright
