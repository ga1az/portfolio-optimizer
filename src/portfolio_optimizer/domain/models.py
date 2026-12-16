import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

from portfolio_optimizer.domain.errors import (
    DomainError,
    InvalidInputError,
    InvalidReturnsDataError,
)
from portfolio_optimizer.domain.result import DomainResult, Err, Ok

_WEIGHT_SUM_TOLERANCE = 1e-6


def _is_finite_real(value: float) -> bool:
    return not isinstance(value, bool) and math.isfinite(value)


def _json_safe_number(value: float) -> float | str:
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _validate_returns_matrix(
    dates: tuple[str, ...],
    tickers: tuple[str, ...],
    returns: tuple[tuple[float, ...], ...],
) -> DomainError | None:
    if not tickers:
        return InvalidReturnsDataError(code="empty_tickers")

    if any(not ticker or not ticker.strip() for ticker in tickers):
        return InvalidReturnsDataError(code="blank_ticker")

    if len(set(tickers)) != len(tickers):
        return InvalidReturnsDataError(
            code="duplicate_tickers",
            details={"count": len(tickers), "unique_count": len(set(tickers))},
        )

    if len(returns) < 2:
        return InvalidReturnsDataError(
            code="insufficient_observations",
            details={"observations": len(returns), "minimum": 2},
        )

    if len(dates) != len(returns):
        return InvalidReturnsDataError(
            code="dates_returns_length_mismatch",
            details={"dates": len(dates), "observations": len(returns)},
        )

    if any(not date or not date.strip() for date in dates):
        return InvalidReturnsDataError(code="blank_date")

    expected_cols = len(tickers)
    for row_index, row in enumerate(returns):
        if len(row) != expected_cols:
            return InvalidReturnsDataError(
                code="row_length_mismatch",
                details={
                    "row_index": row_index,
                    "expected": expected_cols,
                    "actual": len(row),
                },
            )
        for col_index, value in enumerate(row):
            if not _is_finite_real(value):
                return InvalidReturnsDataError(
                    code="non_finite_return",
                    details={
                        "row_index": row_index,
                        "ticker": tickers[col_index],
                        "value": _json_safe_number(value),
                    },
                )

    return None


def _validate_constraints(risk_level: float, max_weight: float) -> DomainError | None:
    if not _is_finite_real(risk_level) or risk_level <= 0.0:
        return InvalidInputError(
            code="invalid_risk_level",
            details={"risk_level": _json_safe_number(risk_level)},
        )

    if not _is_finite_real(max_weight) or max_weight <= 0.0 or max_weight > 1.0:
        return InvalidInputError(
            code="invalid_max_weight",
            details={"max_weight": _json_safe_number(max_weight)},
        )

    return None


def _validate_optimal_portfolio(weights: Mapping[str, float]) -> DomainError | None:
    if not weights:
        return InvalidInputError(code="empty_portfolio")

    total_weight = 0.0
    for ticker, weight in weights.items():
        if not ticker or not ticker.strip():
            return InvalidInputError(code="blank_ticker")
        if not _is_finite_real(weight) or weight < 0.0:
            return InvalidInputError(
                code="invalid_weight",
                details={"ticker": ticker, "weight": _json_safe_number(weight)},
            )
        total_weight += weight

    if not math.isclose(total_weight, 1.0, rel_tol=0.0, abs_tol=_WEIGHT_SUM_TOLERANCE):
        return InvalidInputError(
            code="weights_sum_mismatch",
            details={
                "sum": _json_safe_number(total_weight),
                "expected": 1.0,
                "tolerance": _WEIGHT_SUM_TOLERANCE,
            },
        )

    return None


@dataclass(frozen=True)
class ReturnsMatrix:
    dates: tuple[str, ...]
    tickers: tuple[str, ...]
    returns: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        error = _validate_returns_matrix(self.dates, self.tickers, self.returns)
        if error is not None:
            raise ValueError(error.code)

    @classmethod
    def create(
        cls,
        dates: Sequence[str],
        tickers: Sequence[str],
        returns: Sequence[Sequence[float]],
    ) -> DomainResult["ReturnsMatrix"]:
        dates_tuple = tuple(dates)
        tickers_tuple = tuple(tickers)
        returns_tuple = tuple(tuple(row) for row in returns)
        error = _validate_returns_matrix(dates_tuple, tickers_tuple, returns_tuple)
        if error is not None:
            return Err(error)
        return Ok(cls(dates=dates_tuple, tickers=tickers_tuple, returns=returns_tuple))

    @property
    def num_assets(self) -> int:
        return len(self.tickers)

    @property
    def num_observations(self) -> int:
        return len(self.returns)


@dataclass(frozen=True)
class OptimizationConstraints:
    risk_level: float
    max_weight: float

    def __post_init__(self) -> None:
        error = _validate_constraints(self.risk_level, self.max_weight)
        if error is not None:
            raise ValueError(error.code)

    @classmethod
    def create(
        cls,
        risk_level: float,
        max_weight: float,
    ) -> DomainResult["OptimizationConstraints"]:
        error = _validate_constraints(risk_level, max_weight)
        if error is not None:
            return Err(error)
        return Ok(cls(risk_level=float(risk_level), max_weight=float(max_weight)))


@dataclass(frozen=True)
class OptimalPortfolio:
    weights: Mapping[str, float]

    def __post_init__(self) -> None:
        error = _validate_optimal_portfolio(self.weights)
        if error is not None:
            raise ValueError(error.code)
        frozen_weights = MappingProxyType({k: float(v) for k, v in self.weights.items()})
        object.__setattr__(self, "weights", frozen_weights)

    @classmethod
    def create(cls, weights: Mapping[str, float]) -> DomainResult["OptimalPortfolio"]:
        error = _validate_optimal_portfolio(weights)
        if error is not None:
            return Err(error)
        return Ok(cls(weights=weights))
