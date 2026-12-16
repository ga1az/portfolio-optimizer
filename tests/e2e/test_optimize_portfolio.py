import asyncio
import logging
import math
import threading
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from scipy.optimize import OptimizeResult

from portfolio_optimizer.domain.models import (
    OptimalPortfolio,
    OptimizationConstraints,
    ReturnsMatrix,
)
from portfolio_optimizer.domain.result import DomainResult
from portfolio_optimizer.infrastructure.optimizers import wasserstein_dro_cvar as opt_mod
from portfolio_optimizer.infrastructure.optimizers.wasserstein_dro_cvar import (
    WassersteinDROCVaROptimizer,
)
from portfolio_optimizer.infrastructure.settings import AppSettings
from portfolio_optimizer.presentation.factory import create_app
from portfolio_optimizer.presentation.middleware import MULTIPART_OVERHEAD_BYTES

SAMPLE_RETURNS_PATH = Path(__file__).resolve().parents[2] / "data" / "sample_returns.csv"

EXPECTED_SAMPLE_TICKERS = {
    "SPY US Equity",
    "FTEC US Equity",
    "KOMP US Equity",
    "QQQM US Equity",
    "SOXX US Equity",
    "FLCH US Equity",
    "VUG US Equity",
    "IAUM US Equity",
    "FLIN US Equity",
    "XLY US Equity",
    "BIL US Equity",
    "CEMB US Equity",
}

DEFENSIVE_TICKERS = (
    "BIL US Equity",
    "CEMB US Equity",
    "IAUM US Equity",
)


def _sample_csv_bytes() -> bytes:
    return SAMPLE_RETURNS_PATH.read_bytes()


def test_optimize_portfolio_happy_path_sample_returns(client: TestClient) -> None:
    response = client.post(
        "/optimize-portfolio",
        files={"file": ("sample_returns.csv", _sample_csv_bytes(), "text/csv")},
        data={"risk_level": "1.0", "max_weight": "0.15"},
    )

    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"optimal_portfolio"}

    weights: dict[str, float] = body["optimal_portfolio"]
    assert set(weights.keys()) == EXPECTED_SAMPLE_TICKERS
    assert len(weights) == 12
    assert abs(sum(weights.values()) - 1.0) <= 1e-6
    for weight in weights.values():
        assert math.isfinite(weight)
        assert 0.0 <= weight <= 0.15 + 1e-6


def test_optimize_portfolio_binding_risk_budget_rotates_to_defensive_assets(
    client: TestClient,
) -> None:
    response = client.post(
        "/optimize-portfolio",
        files={"file": ("sample_returns.csv", _sample_csv_bytes(), "text/csv")},
        data={"risk_level": "0.25", "max_weight": "0.15"},
    )

    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"optimal_portfolio"}

    weights: dict[str, float] = body["optimal_portfolio"]
    assert set(weights.keys()) == EXPECTED_SAMPLE_TICKERS
    assert abs(sum(weights.values()) - 1.0) <= 1e-6
    for weight in weights.values():
        assert math.isfinite(weight)
        assert 0.0 <= weight <= 0.15 + 1e-6

    defensive_allocation = sum(weights[ticker] for ticker in DEFENSIVE_TICKERS)
    assert defensive_allocation > 0.25


def test_optimize_portfolio_fail_closed_when_risk_level_infeasible(client: TestClient) -> None:
    response = client.post(
        "/optimize-portfolio",
        files={"file": ("sample_returns.csv", _sample_csv_bytes(), "text/csv")},
        data={"risk_level": "0.05", "max_weight": "0.15"},
    )

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "risk_level_infeasible"
    details = body["error"]["details"]
    assert "min_achievable_risk" in details
    assert isinstance(details["min_achievable_risk"], int | float)
    assert details["min_achievable_risk"] > 0.05


def test_optimize_portfolio_fail_closed_when_max_weight_infeasible(client: TestClient) -> None:
    response = client.post(
        "/optimize-portfolio",
        files={"file": ("sample_returns.csv", _sample_csv_bytes(), "text/csv")},
        data={"risk_level": "1.0", "max_weight": "0.05"},
    )

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "infeasible_max_weight"


@pytest.mark.parametrize(
    ("risk_level", "max_weight", "expected_code"),
    [
        ("0", "0.15", "invalid_risk_level"),
        ("-0.5", "0.15", "invalid_risk_level"),
        ("nan", "0.15", "invalid_risk_level"),
        ("NaN", "0.15", "invalid_risk_level"),
        ("inf", "0.15", "invalid_risk_level"),
        ("-inf", "0.15", "invalid_risk_level"),
        ("1e400", "0.15", "invalid_risk_level"),
        ("1.0", "0", "invalid_max_weight"),
        ("1.0", "1.2", "invalid_max_weight"),
        ("1.0", "nan", "invalid_max_weight"),
        ("1.0", "inf", "invalid_max_weight"),
        ("1.0", "-inf", "invalid_max_weight"),
        ("1.0", "1e400", "invalid_max_weight"),
    ],
)
def test_optimize_portfolio_rejects_invalid_numeric_parameters(
    client: TestClient,
    risk_level: str,
    max_weight: str,
    expected_code: str,
) -> None:
    response = client.post(
        "/optimize-portfolio",
        files={"file": ("sample_returns.csv", _sample_csv_bytes(), "text/csv")},
        data={"risk_level": risk_level, "max_weight": max_weight},
    )

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == expected_code
    assert isinstance(body["error"]["details"], dict)


def test_optimize_portfolio_unifies_request_validation_errors(client: TestClient) -> None:
    # Missing required field (risk_level)
    missing_resp = client.post(
        "/optimize-portfolio",
        files={"file": ("sample_returns.csv", _sample_csv_bytes(), "text/csv")},
        data={"max_weight": "0.15"},
    )
    assert missing_resp.status_code == 422
    missing_body = missing_resp.json()
    assert missing_body["error"]["code"] == "request_validation_error"
    assert isinstance(missing_body["error"]["details"]["errors"], list)
    assert missing_body["error"]["details"]["errors"]

    # Non-numeric form field (risk_level=abc)
    bad_type_resp = client.post(
        "/optimize-portfolio",
        files={"file": ("sample_returns.csv", _sample_csv_bytes(), "text/csv")},
        data={"risk_level": "abc", "max_weight": "0.15"},
    )
    assert bad_type_resp.status_code == 422
    bad_type_body = bad_type_resp.json()
    assert bad_type_body["error"]["code"] == "request_validation_error"
    assert isinstance(bad_type_body["error"]["details"]["errors"], list)


def test_optimize_portfolio_unifies_malformed_multipart_and_method_not_allowed(
    client: TestClient,
) -> None:
    bad_multipart_resp = client.post(
        "/optimize-portfolio",
        content=b"--wrong-boundary\r\n",
        headers={"content-type": "multipart/form-data; boundary=expected-boundary"},
    )
    assert bad_multipart_resp.status_code == 400
    assert bad_multipart_resp.headers["x-content-type-options"] == "nosniff"
    assert bad_multipart_resp.headers["x-frame-options"] == "DENY"
    assert bad_multipart_resp.headers["referrer-policy"] == "no-referrer"
    assert bad_multipart_resp.json() == {
        "error": {
            "code": "bad_request",
            "details": {"detail": "Invalid multipart data."},
        }
    }

    get_resp = client.get("/optimize-portfolio")
    assert get_resp.status_code == 405
    assert get_resp.headers["allow"] == "POST"
    assert get_resp.headers["x-content-type-options"] == "nosniff"
    assert get_resp.json() == {
        "error": {
            "code": "method_not_allowed",
            "details": {"detail": "Method Not Allowed"},
        }
    }


@pytest.mark.parametrize(
    "malformed_payload",
    [
        pytest.param(b"", id="empty_file"),
        pytest.param(
            b",AAA,BBB\n2024-01-02,0.01,\n2024-01-03,0.02,0.03\n",
            id="partial_nan_row",
        ),
        pytest.param(
            b",AAA,BBB\n2024-01-02,0.01,abc\n2024-01-03,0.02,0.03\n",
            id="non_numeric_value",
        ),
        pytest.param(b"\xff\xfe\x00\x80", id="invalid_utf8_bytes"),
        pytest.param(
            b",AAA,BBB\nbanana,0.01,0.02\n2024-01-03,0.02,0.03\n",
            id="invalid_date",
        ),
        pytest.param(
            b",AAA,BBB\n2024-01-02,0.01,0.02\n2024-01-02,0.02,0.03\n",
            id="duplicate_date",
        ),
        pytest.param(
            b",AAA,BBB\n2024-01-05,0.01,0.02\n2024-01-03,0.02,0.03\n",
            id="unsorted_dates",
        ),
        pytest.param(
            b",AAA,BBB\n2024-01-02,1e308,0.02\n2024-01-03,0.02,0.03\n",
            id="extreme_return_value",
        ),
    ],
)
def test_optimize_portfolio_rejects_malformed_csv_inputs(
    client: TestClient,
    malformed_payload: bytes,
) -> None:
    response = client.post(
        "/optimize-portfolio",
        files={"file": ("bad.csv", malformed_payload, "text/csv")},
        data={"risk_level": "1.0", "max_weight": "0.6"},
    )

    assert response.status_code == 422
    body = response.json()
    assert "error" in body
    assert isinstance(body["error"]["code"], str)
    assert body["error"]["code"]
    assert isinstance(body["error"]["details"], dict)


@pytest.mark.parametrize(
    "extreme_payload",
    [
        pytest.param(
            b",AAA,BBB\n2024-01-02,-1.5,0.02\n2024-01-03,0.02,0.03\n",
            id="below_minus_100_pct",
        ),
        pytest.param(
            b",AAA,BBB\n2024-01-02,5.0,0.02\n2024-01-03,0.02,0.03\n",
            id="above_plus_400_pct",
        ),
        pytest.param(
            b",AAA,BBB\n2024-01-02,999999,0.02\n2024-01-03,0.02,0.03\n",
            id="spike_999999",
        ),
        pytest.param(
            b",AAA,BBB\n2024-01-02,5.0,-8.0\n2024-01-03,1.5,2.1\n",
            id="percentage_x100_csv",
        ),
        pytest.param(
            b",AAA,BBB\n2024-01-02,1e308,0.02\n2024-01-03,0.02,0.03\n",
            id="huge_float_1e308",
        ),
    ],
)
def test_optimize_portfolio_rejects_extreme_return_with_specific_code(
    client: TestClient,
    extreme_payload: bytes,
) -> None:
    response = client.post(
        "/optimize-portfolio",
        files={"file": ("extreme.csv", extreme_payload, "text/csv")},
        data={"risk_level": "1.0", "max_weight": "0.6"},
    )

    assert response.status_code == 422
    body = response.json()
    assert body["error"]["code"] == "extreme_return_value"
    assert body["error"]["details"]["expected_units"] == "daily_decimal_ratio"


def test_optimize_portfolio_rejects_oversized_upload_with_413() -> None:
    max_csv_bytes = 64
    max_body_bytes = max_csv_bytes + MULTIPART_OVERHEAD_BYTES
    small_limit_app = create_app(AppSettings(environment="test", max_csv_bytes=max_csv_bytes))
    oversized_csv = (
        b",AAA,BBB\n"
        b"2024-01-02,0.01,0.02\n"
        b"2024-01-03,0.01,0.02\n"
        b"2024-01-04,0.01,0.02\n"
        b"2024-01-05,0.01,0.02\n"
    )
    assert len(oversized_csv) > max_csv_bytes

    with TestClient(small_limit_app) as small_client:
        # 1. Exact CSV file boundary enforced inside portfolio handler/parser
        response = small_client.post(
            "/optimize-portfolio",
            files={"file": ("too_large.csv", oversized_csv, "text/csv")},
            data={"risk_level": "1.0", "max_weight": "0.6"},
        )

        assert response.status_code == 413
        body = response.json()
        assert body["error"]["code"] == "file_too_large"
        assert body["error"]["details"]["max_bytes"] == max_csv_bytes
        assert response.headers["x-content-type-options"] == "nosniff"
        assert response.headers["x-frame-options"] == "DENY"
        assert response.headers["referrer-policy"] == "no-referrer"

        # 2. Early Content-Length header rejection in pure ASGI middleware before reading body
        header_resp = small_client.post(
            "/optimize-portfolio",
            files={"file": ("small.csv", b",A\n2024-01-02,0.01\n2024-01-03,0.02\n", "text/csv")},
            data={"risk_level": "1.0", "max_weight": "1.0"},
            headers={"content-length": "999999999"},
        )
        assert header_resp.status_code == 413
        assert header_resp.json() == {
            "error": {
                "code": "file_too_large",
                "details": {
                    "max_bytes": max_body_bytes,
                    "received_bytes": 999999999,
                },
            }
        }
        assert header_resp.headers["x-content-type-options"] == "nosniff"

        # 3. Malformed / negative Content-Length header rejected fail-closed with 413
        for bad_cl in ("not-an-int", "-1"):
            bad_header_resp = small_client.post(
                "/optimize-portfolio",
                files={
                    "file": ("small.csv", b",A\n2024-01-02,0.01\n2024-01-03,0.02\n", "text/csv")
                },
                data={"risk_level": "1.0", "max_weight": "1.0"},
                headers={"content-length": bad_cl},
            )
            assert bad_header_resp.status_code == 413
            assert bad_header_resp.json() == {
                "error": {
                    "code": "file_too_large",
                    "details": {
                        "max_bytes": max_body_bytes,
                        "received_bytes": bad_cl,
                    },
                }
            }

    # 4. True chunked streaming POST without Content-Length aborts mid-stream without reading all
    chunks_yielded = 0
    chunk_size = 16_384

    async def _chunked_multipart_attack() -> AsyncIterator[bytes]:
        nonlocal chunks_yielded
        boundary_head = (
            b"----boundary\r\n"
            b'Content-Disposition: form-data; name="file"; filename="huge.csv"\r\n'
            b"Content-Type: text/csv\r\n\r\n"
            b",AAA,BBB\n"
        )
        for idx in range(12):
            if idx >= 6:
                raise AssertionError("Streaming body guard failed to abort before chunk 6")
            chunks_yielded += 1
            if idx == 0:
                yield boundary_head + b"0" * (chunk_size - len(boundary_head))
            else:
                yield b"0" * chunk_size

    async def _send_chunked() -> httpx.Response:
        transport = httpx.ASGITransport(app=small_limit_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as async_client:
            return await async_client.post(
                "/optimize-portfolio",
                content=_chunked_multipart_attack(),
                headers={"content-type": "multipart/form-data; boundary=--boundary"},
            )

    chunked_resp = asyncio.run(_send_chunked())
    assert chunked_resp.status_code == 413
    assert chunks_yielded == 5
    assert chunked_resp.json() == {
        "error": {
            "code": "file_too_large",
            "details": {
                "max_bytes": max_body_bytes,
                "received_bytes": 5 * chunk_size,
            },
        }
    }
    assert chunked_resp.headers["x-content-type-options"] == "nosniff"


def test_optimize_portfolio_enforces_csv_row_and_asset_caps() -> None:
    capped_app = create_app(AppSettings(environment="test", max_csv_rows=2, max_csv_assets=2))
    with TestClient(capped_app) as capped_client:
        too_many_assets_resp = capped_client.post(
            "/optimize-portfolio",
            files={
                "file": (
                    "wide.csv",
                    b",A,B,C\n2024-01-02,0.01,0.02,0.03\n2024-01-03,0.01,0.02,0.03\n",
                    "text/csv",
                )
            },
            data={"risk_level": "1.0", "max_weight": "1.0"},
        )
        assert too_many_assets_resp.status_code == 422
        assert too_many_assets_resp.json()["error"]["code"] == "too_many_assets"

        too_many_rows_resp = capped_client.post(
            "/optimize-portfolio",
            files={
                "file": (
                    "tall.csv",
                    (b",A,B\n2024-01-02,0.01,0.02\n2024-01-03,0.01,0.02\n2024-01-04,0.01,0.02\n"),
                    "text/csv",
                )
            },
            data={"risk_level": "1.0", "max_weight": "1.0"},
        )
        assert too_many_rows_resp.status_code == 422
        assert too_many_rows_resp.json()["error"]["code"] == "too_many_rows"


def test_optimize_portfolio_does_not_block_event_loop_during_solve(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    solve_started = threading.Event()
    allow_finish = threading.Event()
    real_optimize = WassersteinDROCVaROptimizer.optimize

    def _blocking_optimize(
        self: WassersteinDROCVaROptimizer,
        returns: ReturnsMatrix,
        constraints: OptimizationConstraints,
    ) -> DomainResult[OptimalPortfolio]:
        solve_started.set()
        released = allow_finish.wait(timeout=3.0)
        assert released, "Health request failed to unblock while optimizer ran in threadpool"
        return real_optimize(self, returns, constraints)

    monkeypatch.setattr(WassersteinDROCVaROptimizer, "optimize", _blocking_optimize)
    app = create_app(AppSettings(environment="test"))

    async def _run_concurrent() -> tuple[httpx.Response, httpx.Response]:
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as async_client:
            opt_task = asyncio.create_task(
                async_client.post(
                    "/optimize-portfolio",
                    files={"file": ("sample_returns.csv", _sample_csv_bytes(), "text/csv")},
                    data={"risk_level": "1.0", "max_weight": "0.15"},
                )
            )
            # Wait for the threadpool worker to enter the blocking optimizer
            for _ in range(200):
                if solve_started.is_set():
                    break
                await asyncio.sleep(0.01)
            assert solve_started.is_set(), "Optimizer did not start"

            # Must complete immediately even while optimization is blocked
            health_resp = await asyncio.wait_for(async_client.get("/health"), timeout=1.0)
            allow_finish.set()
            opt_resp = await asyncio.wait_for(opt_task, timeout=3.0)
            return health_resp, opt_resp

    health_resp, opt_resp = asyncio.run(_run_concurrent())
    assert health_resp.status_code == 200
    assert health_resp.json()["status"] == "ok"
    assert opt_resp.status_code == 200
    assert set(opt_resp.json()["optimal_portfolio"].keys()) == EXPECTED_SAMPLE_TICKERS


def test_optimize_portfolio_concurrency_admission_control_returns_503(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    solve_started = threading.Event()
    allow_finish = threading.Event()
    real_optimize = WassersteinDROCVaROptimizer.optimize

    def _blocking_optimize(
        self: WassersteinDROCVaROptimizer,
        returns: ReturnsMatrix,
        constraints: OptimizationConstraints,
    ) -> DomainResult[OptimalPortfolio]:
        if not solve_started.is_set():
            solve_started.set()
            assert allow_finish.wait(timeout=3.0)
        return real_optimize(self, returns, constraints)

    monkeypatch.setattr(WassersteinDROCVaROptimizer, "optimize", _blocking_optimize)
    saturated_app = create_app(AppSettings(environment="test", max_concurrent_solves=1))

    async def _exercise_admission() -> tuple[
        httpx.Response,
        httpx.Response,
        httpx.Response,
        httpx.Response,
    ]:
        transport = httpx.ASGITransport(app=saturated_app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as async_client:
            first_task = asyncio.create_task(
                async_client.post(
                    "/optimize-portfolio",
                    files={"file": ("sample_returns.csv", _sample_csv_bytes(), "text/csv")},
                    data={"risk_level": "1.0", "max_weight": "0.15"},
                )
            )
            for _ in range(200):
                if solve_started.is_set():
                    break
                await asyncio.sleep(0.01)
            assert solve_started.is_set(), "First solve never acquired semaphore slot"

            # Second concurrent request must fail fast with 503 + Retry-After: 2
            busy_resp = await asyncio.wait_for(
                async_client.post(
                    "/optimize-portfolio",
                    files={"file": ("sample_returns.csv", _sample_csv_bytes(), "text/csv")},
                    data={"risk_level": "1.0", "max_weight": "0.15"},
                ),
                timeout=1.0,
            )
            # Async /health must still respond immediately while saturated
            health_resp = await asyncio.wait_for(async_client.get("/health"), timeout=1.0)

            allow_finish.set()
            first_resp = await asyncio.wait_for(first_task, timeout=3.0)

            # Semaphore must be released in finally so subsequent request succeeds
            after_release_resp = await asyncio.wait_for(
                async_client.post(
                    "/optimize-portfolio",
                    files={"file": ("sample_returns.csv", _sample_csv_bytes(), "text/csv")},
                    data={"risk_level": "1.0", "max_weight": "0.15"},
                ),
                timeout=3.0,
            )
            return first_resp, busy_resp, health_resp, after_release_resp

    first_resp, busy_resp, health_resp, after_release_resp = asyncio.run(_exercise_admission())
    assert first_resp.status_code == 200
    assert busy_resp.status_code == 503
    assert busy_resp.headers["retry-after"] == "2"
    assert busy_resp.headers["x-content-type-options"] == "nosniff"
    assert busy_resp.json() == {
        "error": {
            "code": "server_busy",
            "details": {"max_concurrent_solves": 1},
        }
    }
    assert health_resp.status_code == 200
    assert after_release_resp.status_code == 200


def test_optimize_portfolio_solver_timeout_returns_503_with_retry_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def _fake_timeout(*_args: Any, **_kwargs: Any) -> OptimizeResult:
        return OptimizeResult(status=1, success=False, x=None, fun=None, message="time limit")

    monkeypatch.setattr(opt_mod, "linprog", _fake_timeout)
    timeout_app = create_app(AppSettings(environment="test", solver_time_limit_seconds=2.5))

    with TestClient(timeout_app) as timeout_client:
        response = timeout_client.post(
            "/optimize-portfolio",
            files={"file": ("sample_returns.csv", _sample_csv_bytes(), "text/csv")},
            data={"risk_level": "0.30", "max_weight": "0.15"},
        )

    assert response.status_code == 503
    assert response.headers["retry-after"] == "5"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.json() == {
        "error": {
            "code": "solver_time_limit_exceeded",
            "details": {"time_limit_seconds": 2.5},
        }
    }


def test_create_app_applies_log_level_setting() -> None:
    pkg_logger = logging.getLogger("portfolio_optimizer")
    previous_level = pkg_logger.level
    try:
        create_app(AppSettings(environment="test", log_level="DEBUG"))
        assert pkg_logger.level == logging.DEBUG
        create_app(AppSettings(environment="test", log_level="WARNING"))
        assert pkg_logger.level == logging.WARNING
    finally:
        pkg_logger.setLevel(previous_level)


def test_openapi_documents_optimize_portfolio_multipart_endpoint(client: TestClient) -> None:
    response = client.get("/openapi.json")

    assert response.status_code == 200
    schema = response.json()
    assert "/optimize-portfolio" in schema["paths"]

    post_spec = schema["paths"]["/optimize-portfolio"]["post"]
    request_content = post_spec["requestBody"]["content"]
    assert "multipart/form-data" in request_content
    assert "200" in post_spec["responses"]
    assert "413" in post_spec["responses"]
    assert "422" in post_spec["responses"]
    assert "500" in post_spec["responses"]
    assert "503" in post_spec["responses"]

    for status_code in ("413", "422", "500", "503"):
        error_schema = post_spec["responses"][status_code]["content"]["application/json"]["schema"]
        assert error_schema == {"$ref": "#/components/schemas/ErrorResponse"}

    error_def = schema["components"]["schemas"]["ErrorResponse"]
    assert "error" in error_def["properties"]

    resp_503 = post_spec["responses"]["503"]
    assert "Retry-After" in resp_503["headers"]
