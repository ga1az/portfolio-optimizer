import dataclasses
import json
import math
from collections.abc import MutableMapping
from typing import cast

import pytest
from pydantic import ValidationError

from portfolio_optimizer.domain.errors import (
    DomainError,
    InfeasiblePortfolioError,
    InvalidInputError,
    InvalidReturnsDataError,
    SolverTimeoutError,
)
from portfolio_optimizer.domain.models import (
    OptimalPortfolio,
    OptimizationConstraints,
    ReturnsMatrix,
)
from portfolio_optimizer.domain.result import DomainResult, Err, Ok
from portfolio_optimizer.infrastructure.settings import AppSettings
from portfolio_optimizer.presentation.error_mapper import (
    map_domain_error,
    map_request_validation_error,
)


def test_result_ok_and_err_pattern_matching_and_immutability() -> None:
    ok_res: DomainResult[int] = Ok(42)
    err_res: DomainResult[int] = Err(InvalidInputError(code="bad_value"))

    match ok_res:
        case Ok(value):
            assert value == 42
        case Err():
            pytest.fail("Expected Ok")

    match err_res:
        case Err(error):
            assert isinstance(error, InvalidInputError)
            assert error.code == "bad_value"
        case Ok():
            pytest.fail("Expected Err")

    field_name = "value"
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(ok_res, field_name, 99)


def test_domain_error_details_are_immutable_and_code_validated() -> None:
    source_details: dict[str, object] = {"field": "risk_level"}
    error = InvalidInputError(code="invalid_risk_level", details=source_details)
    source_details["field"] = "mutated"

    assert error.details["field"] == "risk_level"
    with pytest.raises(TypeError):
        cast(MutableMapping[str, object], error.details)["extra"] = "nope"

    with pytest.raises(ValueError, match="non-empty"):
        DomainError(code="   ")


def test_returns_matrix_create_valid() -> None:
    result = ReturnsMatrix.create(
        dates=["2024-01-02", "2024-01-03", "2024-01-04"],
        tickers=["SPY", "BIL"],
        returns=[[0.01, 0.0002], [-0.005, 0.0001], [0.004, 0.0002]],
    )

    assert isinstance(result, Ok)
    matrix = result.value
    assert matrix.num_assets == 2
    assert matrix.num_observations == 3
    assert matrix.tickers == ("SPY", "BIL")
    assert matrix.dates == ("2024-01-02", "2024-01-03", "2024-01-04")


@pytest.mark.parametrize(
    ("dates", "tickers", "returns", "expected_code"),
    [
        (["2024-01-02", "2024-01-03"], [], [[], []], "empty_tickers"),
        (["2024-01-02", "2024-01-03"], ["SPY", "   "], [[0.01, 0.02], [0.0, 0.01]], "blank_ticker"),
        (
            ["2024-01-02", "2024-01-03"],
            ["SPY", "SPY"],
            [[0.01, 0.02], [0.0, 0.01]],
            "duplicate_tickers",
        ),
        (["2024-01-02"], ["SPY"], [[0.01]], "insufficient_observations"),
        (
            ["2024-01-02"],
            ["SPY"],
            [[0.01], [0.02]],
            "dates_returns_length_mismatch",
        ),
        (["2024-01-02", " "], ["SPY"], [[0.01], [0.02]], "blank_date"),
        (
            ["2024-01-02", "2024-01-03"],
            ["SPY", "BIL"],
            [[0.01, 0.02], [0.03]],
            "row_length_mismatch",
        ),
        (
            ["2024-01-02", "2024-01-03"],
            ["SPY"],
            [[0.01], [math.nan]],
            "non_finite_return",
        ),
        (
            ["2024-01-02", "2024-01-03"],
            ["SPY"],
            [[math.inf], [0.02]],
            "non_finite_return",
        ),
        (
            ["2024-01-02", "2024-01-03"],
            ["SPY"],
            [[-math.inf], [0.02]],
            "non_finite_return",
        ),
    ],
)
def test_returns_matrix_create_invalid(
    dates: list[str],
    tickers: list[str],
    returns: list[list[float]],
    expected_code: str,
) -> None:
    result = ReturnsMatrix.create(dates=dates, tickers=tickers, returns=returns)

    assert isinstance(result, Err)
    assert isinstance(result.error, InvalidReturnsDataError)
    assert result.error.code == expected_code


def test_returns_matrix_direct_init_enforces_invariants() -> None:
    with pytest.raises(ValueError, match="empty_tickers"):
        ReturnsMatrix(dates=("2024-01-02", "2024-01-03"), tickers=(), returns=((), ()))


def test_optimization_constraints_create_valid() -> None:
    result = OptimizationConstraints.create(risk_level=0.15, max_weight=1.0)

    assert isinstance(result, Ok)
    assert result.value.risk_level == 0.15
    assert result.value.max_weight == 1.0


@pytest.mark.parametrize(
    ("risk_level", "max_weight", "expected_code"),
    [
        (0.0, 0.5, "invalid_risk_level"),
        (-0.1, 0.5, "invalid_risk_level"),
        (math.nan, 0.5, "invalid_risk_level"),
        (math.inf, 0.5, "invalid_risk_level"),
        (True, 0.5, "invalid_risk_level"),
        (0.15, 0.0, "invalid_max_weight"),
        (0.15, -0.2, "invalid_max_weight"),
        (0.15, 1.0001, "invalid_max_weight"),
        (0.15, math.nan, "invalid_max_weight"),
        (0.15, math.inf, "invalid_max_weight"),
        (0.15, True, "invalid_max_weight"),
    ],
)
def test_optimization_constraints_create_invalid(
    risk_level: float,
    max_weight: float,
    expected_code: str,
) -> None:
    result = OptimizationConstraints.create(risk_level=risk_level, max_weight=max_weight)

    assert isinstance(result, Err)
    assert isinstance(result.error, InvalidInputError)
    assert result.error.code == expected_code


def test_optimization_constraints_direct_init_enforces_invariants() -> None:
    with pytest.raises(ValueError, match="invalid_risk_level"):
        OptimizationConstraints(risk_level=-1.0, max_weight=0.5)


def test_optimal_portfolio_create_valid_and_immutable() -> None:
    raw_weights = {"SPY": 0.6, "BIL": 0.4}
    result = OptimalPortfolio.create(raw_weights)
    raw_weights["SPY"] = 0.99

    assert isinstance(result, Ok)
    portfolio = result.value
    assert portfolio.weights["SPY"] == 0.6
    assert portfolio.weights["BIL"] == 0.4
    with pytest.raises(TypeError):
        cast(MutableMapping[str, float], portfolio.weights)["SPY"] = 0.5


def test_optimal_portfolio_accepts_sum_within_tolerance() -> None:
    result = OptimalPortfolio.create({"SPY": 0.5, "BIL": 0.5 + 5e-7})

    assert isinstance(result, Ok)


@pytest.mark.parametrize(
    ("weights", "expected_code"),
    [
        ({}, "empty_portfolio"),
        ({"": 1.0}, "blank_ticker"),
        ({"SPY": -0.1, "BIL": 1.1}, "invalid_weight"),
        ({"SPY": math.nan, "BIL": 1.0}, "invalid_weight"),
        ({"SPY": math.inf, "BIL": 0.0}, "invalid_weight"),
        ({"SPY": True}, "invalid_weight"),
        ({"SPY": 0.5, "BIL": 0.4}, "weights_sum_mismatch"),
        ({"SPY": 0.5, "BIL": 0.5 + 2e-6}, "weights_sum_mismatch"),
    ],
)
def test_optimal_portfolio_create_invalid(
    weights: dict[str, float],
    expected_code: str,
) -> None:
    result = OptimalPortfolio.create(weights)

    assert isinstance(result, Err)
    assert isinstance(result.error, InvalidInputError)
    assert result.error.code == expected_code


def test_optimal_portfolio_direct_init_enforces_invariants() -> None:
    with pytest.raises(ValueError, match="weights_sum_mismatch"):
        OptimalPortfolio(weights={"SPY": 0.5})


def test_map_domain_error_known_subclasses_and_fallback() -> None:
    input_status, input_body, input_headers = map_domain_error(
        InvalidInputError(code="invalid_max_weight", details={"max_weight": 1.5})
    )
    assert input_status == 422
    assert input_headers == {}
    assert input_body == {
        "error": {
            "code": "invalid_max_weight",
            "details": {"max_weight": 1.5},
        }
    }

    returns_status, returns_body, returns_headers = map_domain_error(
        InvalidReturnsDataError(code="empty_tickers", details={"rows": 0})
    )
    assert returns_status == 422
    assert returns_headers == {}
    assert returns_body == {
        "error": {
            "code": "empty_tickers",
            "details": {"rows": 0},
        }
    }

    infeasible_status, infeasible_body, infeasible_headers = map_domain_error(
        InfeasiblePortfolioError(code="infeasible_risk_level", details={"min_risk": 0.02})
    )
    assert infeasible_status == 422
    assert infeasible_headers == {}
    assert infeasible_body == {
        "error": {
            "code": "infeasible_risk_level",
            "details": {"min_risk": 0.02},
        }
    }

    timeout_status, timeout_body, timeout_headers = map_domain_error(
        SolverTimeoutError(details={"time_limit_seconds": 5.0})
    )
    assert timeout_status == 503
    assert timeout_headers == {"Retry-After": "5"}
    assert timeout_body == {
        "error": {
            "code": "solver_time_limit_exceeded",
            "details": {"time_limit_seconds": 5.0},
        }
    }

    class UnexpectedDomainError(DomainError):
        pass

    fallback_status, fallback_body, fallback_headers = map_domain_error(
        UnexpectedDomainError(code="secret_internal_failure", details={"token": "abc"})
    )
    assert fallback_status == 500
    assert fallback_headers == {}
    assert fallback_body == {
        "error": {
            "code": "internal_error",
            "details": {},
        }
    }

    too_large_status, too_large_body, too_large_headers = map_domain_error(
        InvalidInputError(
            code="file_too_large",
            details={"max_bytes": 64, "received_bytes": 128},
        )
    )
    assert too_large_status == 413
    assert too_large_headers == {}
    assert too_large_body == {
        "error": {
            "code": "file_too_large",
            "details": {"max_bytes": 64, "received_bytes": 128},
        }
    }


def test_non_finite_domain_and_validation_errors_are_json_safe() -> None:
    bad_constraints = OptimizationConstraints.create(risk_level=math.nan, max_weight=0.5)
    assert isinstance(bad_constraints, Err)
    assert bad_constraints.error.details["risk_level"] == "nan"

    bad_max_weight = OptimizationConstraints.create(risk_level=0.5, max_weight=math.inf)
    assert isinstance(bad_max_weight, Err)
    assert bad_max_weight.error.details["max_weight"] == "inf"

    bad_matrix = ReturnsMatrix.create(
        dates=["2024-01-02", "2024-01-03"],
        tickers=["SPY"],
        returns=[[-math.inf], [0.01]],
    )
    assert isinstance(bad_matrix, Err)
    assert bad_matrix.error.details["value"] == "-inf"

    bad_portfolio = OptimalPortfolio.create({"SPY": math.nan, "BIL": 1.0})
    assert isinstance(bad_portfolio, Err)
    assert bad_portfolio.error.details["weight"] == "nan"

    nested_err = InvalidInputError(
        code="nested_non_finite",
        details={
            "bad_list": [math.nan, math.inf, -math.inf, 1.5, None, True],
            "bad_tuple": (math.nan, ValueError("boom")),
            "nested_map": {"inner": math.inf},
        },
    )
    status_code, payload, headers = map_domain_error(nested_err)
    assert status_code == 422
    assert headers == {}
    serialized = json.dumps(payload, allow_nan=False)
    assert '"nan"' in serialized
    assert '"inf"' in serialized
    assert '"-inf"' in serialized

    val_status, val_payload = map_request_validation_error(
        [{"loc": ("body", "risk_level"), "input": math.nan, "ctx": {"error": ValueError("bad")}}]
    )
    assert val_status == 422
    assert val_payload["error"] == {
        "code": "request_validation_error",
        "details": {
            "errors": [
                {
                    "loc": ["body", "risk_level"],
                    "input": "nan",
                    "ctx": {"error": "bad"},
                }
            ]
        },
    }
    json.dumps(val_payload, allow_nan=False)


def test_app_settings_env_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PORTFOLIO_APP_NAME", "Custom Optimizer")
    monkeypatch.setenv("PORTFOLIO_ENVIRONMENT", "production")
    monkeypatch.setenv("PORTFOLIO_DEBUG", "true")
    monkeypatch.setenv("PORTFOLIO_LOG_LEVEL", "DEBUG")
    monkeypatch.setenv("PORTFOLIO_MAX_CSV_ROWS", "5000")
    monkeypatch.setenv("PORTFOLIO_MAX_CSV_ASSETS", "100")
    monkeypatch.setenv("PORTFOLIO_SOLVER_TIME_LIMIT_SECONDS", "2.5")
    monkeypatch.setenv("PORTFOLIO_MAX_CONCURRENT_SOLVES", "4")

    settings = AppSettings()

    assert settings.app_name == "Custom Optimizer"
    assert settings.environment == "production"
    assert settings.debug is True
    assert settings.log_level == "DEBUG"
    assert settings.max_csv_rows == 5000
    assert settings.max_csv_assets == 100
    assert settings.solver_time_limit_seconds == 2.5
    assert settings.max_concurrent_solves == 4

    with pytest.raises(ValidationError):
        AppSettings(max_csv_rows=1)
    with pytest.raises(ValidationError):
        AppSettings(max_csv_assets=0)
    with pytest.raises(ValidationError):
        AppSettings(solver_time_limit_seconds=math.inf)
    with pytest.raises(ValidationError):
        AppSettings(max_concurrent_solves=0)
