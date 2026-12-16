#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_PATH="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${PROJECT_PATH}"

IMAGE_NAME="${IMAGE_NAME:-portfolio-optimizer:smoke}"
CONTAINER_NAME="${CONTAINER_NAME:-portfolio-optimizer-smoke-$$}"
SMOKE_PORT="${SMOKE_PORT:-18080}"
BASE_URL="http://127.0.0.1:${SMOKE_PORT}"
MAX_WAIT_SECONDS="${MAX_WAIT_SECONDS:-20}"

CONTAINER_STARTED=false
ROOT_BODY=""
HEALTH_BODY=""
DOCS_BODY=""
OPENAPI_BODY=""
OPTIMIZE_OK_BODY=""
OPTIMIZE_ERR_BODY=""

cleanup() {
    local exit_code=$?
    rm -f \
        "${ROOT_BODY}" \
        "${HEALTH_BODY}" \
        "${DOCS_BODY}" \
        "${OPENAPI_BODY}" \
        "${OPTIMIZE_OK_BODY}" \
        "${OPTIMIZE_ERR_BODY}" 2>/dev/null || true
    if [[ "${CONTAINER_STARTED}" == "true" ]]; then
        if [[ ${exit_code} -ne 0 ]]; then
            echo "==> Smoke test failed (exit ${exit_code}). Container logs:" >&2
            docker logs "${CONTAINER_NAME}" >&2 || true
        fi
        docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true
    fi
    exit "${exit_code}"
}
trap cleanup EXIT

http_get() {
    local url="$1"
    local body_file="$2"
    curl -sS -o "${body_file}" -w '%{http_code}' "${url}"
}

echo "==> Building Docker image (${IMAGE_NAME})"
docker build -t "${IMAGE_NAME}" .

echo "==> Starting container (${CONTAINER_NAME}) on 127.0.0.1:${SMOKE_PORT}"
docker run -d \
    --name "${CONTAINER_NAME}" \
    -p "127.0.0.1:${SMOKE_PORT}:8080" \
    "${IMAGE_NAME}" >/dev/null
CONTAINER_STARTED=true

echo "==> Waiting up to ${MAX_WAIT_SECONDS}s for ${BASE_URL}/health"
ROOT_BODY="$(mktemp)"
HEALTH_BODY="$(mktemp)"
DOCS_BODY="$(mktemp)"
OPENAPI_BODY="$(mktemp)"
OPTIMIZE_OK_BODY="$(mktemp)"
OPTIMIZE_ERR_BODY="$(mktemp)"

ready=false
for ((i = 1; i <= MAX_WAIT_SECONDS * 2; i++)); do
    status="$(curl -sS -o "${HEALTH_BODY}" -w '%{http_code}' "${BASE_URL}/health" 2>/dev/null || true)"
    if [[ "${status}" == "200" ]]; then
        ready=true
        break
    fi
    sleep 0.5
done

if [[ "${ready}" != "true" ]]; then
    echo "ERROR: Service did not become healthy within ${MAX_WAIT_SECONDS}s" >&2
    exit 1
fi

echo "==> Verifying GET /health"
health_status="$(http_get "${BASE_URL}/health" "${HEALTH_BODY}")"
if [[ "${health_status}" != "200" ]]; then
    echo "ERROR: Expected 200 from /health, got ${health_status}" >&2
    exit 1
fi
python3 -c '
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    payload = json.load(fh)
if payload.get("status") != "ok":
    raise SystemExit(f"Unexpected /health payload: {payload!r}")
' "${HEALTH_BODY}"

echo "==> Verifying GET / (Tie-Out Frontend)"
root_status="$(http_get "${BASE_URL}/" "${ROOT_BODY}")"
if [[ "${root_status}" != "200" ]]; then
    echo "ERROR: Expected 200 from /, got ${root_status}" >&2
    exit 1
fi
if ! grep -q "Optimizar" "${ROOT_BODY}" || ! grep -q "sample_returns.csv" "${ROOT_BODY}"; then
    echo "ERROR: / response did not serve expected Tie-Out frontend HTML" >&2
    exit 1
fi

echo "==> Verifying GET /docs (Scalar)"
docs_status="$(http_get "${BASE_URL}/docs" "${DOCS_BODY}")"
if [[ "${docs_status}" != "200" ]]; then
    echo "ERROR: Expected 200 from /docs, got ${docs_status}" >&2
    exit 1
fi
if ! grep -qi "scalar" "${DOCS_BODY}"; then
    echo "ERROR: /docs response did not reference Scalar" >&2
    exit 1
fi

echo "==> Verifying GET /openapi.json"
openapi_status="$(http_get "${BASE_URL}/openapi.json" "${OPENAPI_BODY}")"
if [[ "${openapi_status}" != "200" ]]; then
    echo "ERROR: Expected 200 from /openapi.json, got ${openapi_status}" >&2
    exit 1
fi
python3 -c '
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    spec = json.load(fh)
if not isinstance(spec, dict) or "openapi" not in spec:
    raise SystemExit("Invalid OpenAPI JSON payload")
' "${OPENAPI_BODY}"

echo "==> Verifying POST /optimize-portfolio (200 happy path)"
optimize_ok_status="$(
    curl -sS -o "${OPTIMIZE_OK_BODY}" -w '%{http_code}' \
        -X POST "${BASE_URL}/optimize-portfolio" \
        -F "file=@data/sample_returns.csv" \
        -F "risk_level=1.0" \
        -F "max_weight=0.15"
)"
if [[ "${optimize_ok_status}" != "200" ]]; then
    echo "ERROR: Expected 200 from /optimize-portfolio, got ${optimize_ok_status}" >&2
    cat "${OPTIMIZE_OK_BODY}" >&2 || true
    exit 1
fi
python3 -c '
import json, math, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    payload = json.load(fh)
if set(payload.keys()) != {"optimal_portfolio"}:
    raise SystemExit(f"Unexpected response keys: {payload!r}")
weights = payload["optimal_portfolio"]
if not isinstance(weights, dict) or len(weights) != 12:
    raise SystemExit(f"Expected 12 tickers in optimal_portfolio, got: {weights!r}")
values = list(weights.values())
if not all(isinstance(w, (int, float)) and math.isfinite(w) for w in values):
    raise SystemExit(f"Non-finite weight detected: {weights!r}")
total = sum(values)
if abs(total - 1.0) > 1e-5:
    raise SystemExit(f"Portfolio weights do not sum to 1.0: sum={total}")
if min(values) < -1e-5 or max(values) > 0.15 + 1e-5:
    raise SystemExit(f"Portfolio weights out of bounds [0, 0.15]: {weights!r}")
' "${OPTIMIZE_OK_BODY}"

echo "==> Verifying POST /optimize-portfolio (422 fail-closed infeasible risk)"
optimize_err_status="$(
    curl -sS -o "${OPTIMIZE_ERR_BODY}" -w '%{http_code}' \
        -X POST "${BASE_URL}/optimize-portfolio" \
        -F "file=@data/sample_returns.csv" \
        -F "risk_level=0.05" \
        -F "max_weight=0.15"
)"
if [[ "${optimize_err_status}" != "422" ]]; then
    echo "ERROR: Expected 422 from /optimize-portfolio, got ${optimize_err_status}" >&2
    cat "${OPTIMIZE_ERR_BODY}" >&2 || true
    exit 1
fi
python3 -c '
import json, sys
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    payload = json.load(fh)
code = payload.get("error", {}).get("code")
if code != "risk_level_infeasible":
    raise SystemExit(f"Expected risk_level_infeasible error code, got: {payload!r}")
' "${OPTIMIZE_ERR_BODY}"

echo "==> All Docker smoke checks passed."
