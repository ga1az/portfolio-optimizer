#!/usr/bin/env bash
set -euo pipefail

echo "==> Installing portfolio-optimizer (editable) and dev/research dependencies..."
uv sync --frozen --all-groups

echo "==> Environment ready: $(python --version) ($(uv --version))"
echo "==> Quick check: ./scripts/ci/run-linter.sh && ./scripts/ci/run-tests.sh"
