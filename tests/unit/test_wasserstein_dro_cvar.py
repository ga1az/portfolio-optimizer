import datetime
import itertools
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from pydantic import ValidationError
from scipy.optimize import OptimizeResult

from portfolio_optimizer.domain.errors import InfeasiblePortfolioError, SolverTimeoutError
from portfolio_optimizer.domain.models import (
    OptimizationConstraints,
    ReturnsMatrix,
)
from portfolio_optimizer.domain.ports import PortfolioOptimizer
from portfolio_optimizer.domain.result import Err, Ok
from portfolio_optimizer.infrastructure.csv_returns_parser import CsvReturnsParser
from portfolio_optimizer.infrastructure.optimizers import wasserstein_dro_cvar as opt_mod
from portfolio_optimizer.infrastructure.optimizers.wasserstein_dro_cvar import (
    WassersteinDROCVaROptimizer,
)
from portfolio_optimizer.infrastructure.settings import AppSettings

SAMPLE_CSV_PATH = Path(__file__).resolve().parents[2] / "data" / "sample_returns.csv"


def _load_sample_returns() -> ReturnsMatrix:
    parsed = CsvReturnsParser().parse(SAMPLE_CSV_PATH.read_bytes())
    assert isinstance(parsed, Ok)
    return parsed.value


def _permute_returns(matrix: ReturnsMatrix, permutation: list[int]) -> ReturnsMatrix:
    tickers = tuple(matrix.tickers[i] for i in permutation)
    rows = tuple(tuple(row[i] for i in permutation) for row in matrix.returns)
    res = ReturnsMatrix.create(dates=matrix.dates, tickers=tickers, returns=rows)
    assert isinstance(res, Ok)
    return res.value


def _worst_case_expected_daily_return(
    matrix: ReturnsMatrix,
    weights: dict[str, float],
    epsilon_multiplier: float,
) -> float:
    r_mat = np.asarray(matrix.returns, dtype=np.float64)
    w_vec = np.array([weights[t] for t in matrix.tickers], dtype=np.float64)
    mu = np.mean(r_mat, axis=0)
    median_vol = float(np.median(np.std(r_mat, axis=0, ddof=1)))
    epsilon = epsilon_multiplier * median_vol
    return float(mu @ w_vec) - epsilon * float(np.max(np.abs(w_vec)))


def test_optimizer_conforms_to_domain_protocol() -> None:
    optimizer: PortfolioOptimizer = WassersteinDROCVaROptimizer()
    assert optimizer is not None


def test_settings_quantitative_defaults_and_env_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    defaults = AppSettings()
    assert defaults.cvar_alpha == 0.95
    assert defaults.wasserstein_epsilon_multiplier == 0.05
    assert defaults.max_csv_bytes == 10 * 1024 * 1024

    monkeypatch.setenv("PORTFOLIO_CVAR_ALPHA", "0.9")
    monkeypatch.setenv("PORTFOLIO_WASSERSTEIN_EPSILON_MULTIPLIER", "0.1")
    monkeypatch.setenv("PORTFOLIO_MAX_CSV_BYTES", "2097152")

    custom = AppSettings()
    assert custom.cvar_alpha == 0.9
    assert custom.wasserstein_epsilon_multiplier == 0.1
    assert custom.max_csv_bytes == 2097152

    monkeypatch.setenv("PORTFOLIO_CVAR_ALPHA", "1.0")
    with pytest.raises(ValidationError):
        AppSettings()


@pytest.mark.parametrize(
    ("alpha", "epsilon_multiplier", "trading_days", "time_limit_seconds"),
    [
        (0.0, 0.05, 252, 5.0),
        (1.0, 0.05, 252, 5.0),
        (-0.2, 0.05, 252, 5.0),
        (1.5, 0.05, 252, 5.0),
        (math.nan, 0.05, 252, 5.0),
        (math.inf, 0.05, 252, 5.0),
        (True, 0.05, 252, 5.0),
        (0.95, -0.01, 252, 5.0),
        (0.95, math.nan, 252, 5.0),
        (0.95, math.inf, 252, 5.0),
        (0.95, True, 252, 5.0),
        (0.95, 0.05, 0, 5.0),
        (0.95, 0.05, -252, 5.0),
        (0.95, 0.05, True, 5.0),
        (0.95, 0.05, 252, 0.0),
        (0.95, 0.05, 252, -1.0),
        (0.95, 0.05, 252, math.nan),
        (0.95, 0.05, 252, math.inf),
        (0.95, 0.05, 252, True),
    ],
)
def test_optimizer_constructor_rejects_invalid_hyperparameters(
    alpha: float,
    epsilon_multiplier: float,
    trading_days: int,
    time_limit_seconds: float,
) -> None:
    with pytest.raises(ValueError):
        WassersteinDROCVaROptimizer(
            alpha=alpha,
            epsilon_multiplier=epsilon_multiplier,
            trading_days_per_year=trading_days,
            time_limit_seconds=time_limit_seconds,
        )


def test_sample_returns_regression_non_binding_and_binding_risk() -> None:
    returns = _load_sample_returns()
    optimizer = WassersteinDROCVaROptimizer()

    # Non-binding risk budget: risk_level=1.0, max_weight=0.15
    unconstrained_risk = OptimizationConstraints(risk_level=1.0, max_weight=0.15)
    res_loose = optimizer.optimize(returns, unconstrained_risk)
    assert isinstance(res_loose, Ok)
    w_loose = dict(res_loose.value.weights)

    assert math.isclose(sum(w_loose.values()), 1.0, abs_tol=1e-6)
    assert all(math.isfinite(v) and 0.0 <= v <= 0.15 + 1e-6 for v in w_loose.values())
    cvar_loose = optimizer.compute_worst_case_cvar(returns, w_loose)
    assert cvar_loose <= 1.0 + 1e-4

    # Binding risk level: risk_level=0.25, max_weight=0.15
    tight_risk = OptimizationConstraints(risk_level=0.25, max_weight=0.15)
    res_tight = optimizer.optimize(returns, tight_risk)
    assert isinstance(res_tight, Ok)
    w_tight = dict(res_tight.value.weights)

    assert math.isclose(sum(w_tight.values()), 1.0, abs_tol=1e-6)
    assert all(math.isfinite(v) and 0.0 <= v <= 0.15 + 1e-6 for v in w_tight.values())
    cvar_tight = optimizer.compute_worst_case_cvar(returns, w_tight)
    assert cvar_tight <= 0.25 + 1e-4
    assert cvar_tight < cvar_loose

    defensive_tickers = ("BIL US Equity", "CEMB US Equity", "IAUM US Equity")
    defensive_loose = sum(w_loose[t] for t in defensive_tickers)
    defensive_tight = sum(w_tight[t] for t in defensive_tickers)
    assert defensive_tight > defensive_loose + 0.10


def test_fail_closed_when_max_weight_makes_simplex_infeasible() -> None:
    returns = _load_sample_returns()  # 12 assets
    optimizer = WassersteinDROCVaROptimizer()
    constraints = OptimizationConstraints(risk_level=0.5, max_weight=0.08)  # 12 * 0.08 = 0.96 < 1

    result = optimizer.optimize(returns, constraints)

    assert isinstance(result, Err)
    assert isinstance(result.error, InfeasiblePortfolioError)
    assert result.error.code == "infeasible_max_weight"
    assert result.error.details == {
        "asset_count": 12,
        "max_weight": 0.08,
        "max_total_weight": 0.96,
    }


def test_fail_closed_when_risk_level_infeasible_reports_exact_min_risk() -> None:
    returns = _load_sample_returns()
    optimizer = WassersteinDROCVaROptimizer()
    constraints = OptimizationConstraints(risk_level=0.05, max_weight=0.15)

    result = optimizer.optimize(returns, constraints)

    assert isinstance(result, Err)
    assert isinstance(result.error, InfeasiblePortfolioError)
    assert result.error.code == "risk_level_infeasible"
    assert result.error.details["requested_risk_level"] == 0.05
    assert result.error.details["risk_metric"] == "annualized_wasserstein_cvar_95"

    min_risk = result.error.details["min_achievable_risk"]
    assert isinstance(min_risk, float)
    assert min_risk > 0.05

    # Verify tightness of min_achievable_risk on both sides of the boundary.
    below = optimizer.optimize(
        returns,
        OptimizationConstraints(risk_level=min_risk - 1e-3, max_weight=0.15),
    )
    assert isinstance(below, Err)
    assert below.error.code == "risk_level_infeasible"

    above = optimizer.optimize(
        returns,
        OptimizationConstraints(risk_level=min_risk + 1e-3, max_weight=0.15),
    )
    assert isinstance(above, Ok)
    achieved_cvar = optimizer.compute_worst_case_cvar(returns, above.value.weights)
    assert achieved_cvar <= min_risk + 1e-3 + 1e-4


def test_exact_determinism() -> None:
    returns = _load_sample_returns()
    optimizer = WassersteinDROCVaROptimizer()
    constraints = OptimizationConstraints(risk_level=0.25, max_weight=0.15)

    first = optimizer.optimize(returns, constraints)
    second = optimizer.optimize(returns, constraints)

    assert isinstance(first, Ok)
    assert isinstance(second, Ok)
    assert dict(first.value.weights) == dict(second.value.weights)


def test_exact_bit_for_bit_permutation_invariance_real_and_symmetric() -> None:
    optimizer = WassersteinDROCVaROptimizer()

    # 1. Real 12-asset universe under reversed and shuffled permutations.
    returns = _load_sample_returns()
    constraints = OptimizationConstraints(risk_level=0.25, max_weight=0.15)
    base = optimizer.optimize(returns, constraints)
    assert isinstance(base, Ok)

    permutations = [
        list(reversed(range(returns.num_assets))),
        [5, 0, 11, 3, 7, 2, 9, 1, 8, 4, 10, 6],
    ]
    for perm in permutations:
        permuted_returns = _permute_returns(returns, perm)
        res = optimizer.optimize(permuted_returns, constraints)
        assert isinstance(res, Ok)
        assert tuple(res.value.weights.keys()) == permuted_returns.tickers
        for ticker in returns.tickers:
            assert res.value.weights[ticker] == base.value.weights[ticker]

    # 2. Symmetric/tied universe where multiple assets have identical returns.
    dates = [f"2024-01-{day:02d}" for day in range(1, 21)]
    base_series = [0.01 if idx % 2 == 0 else -0.008 for idx in range(20)]
    tied_rows = [[val, val, val, 0.001] for val in base_series]
    tied_res = ReturnsMatrix.create(
        dates=dates,
        tickers=["C_ASSET", "A_ASSET", "B_ASSET", "SAFE"],
        returns=tied_rows,
    )
    assert isinstance(tied_res, Ok)
    tied = tied_res.value
    tied_constraints = OptimizationConstraints(risk_level=0.20, max_weight=0.40)

    tied_base = optimizer.optimize(tied, tied_constraints)
    tied_perm = optimizer.optimize(_permute_returns(tied, [2, 3, 0, 1]), tied_constraints)
    assert isinstance(tied_base, Ok)
    assert isinstance(tied_perm, Ok)
    for ticker in tied.tickers:
        assert tied_perm.value.weights[ticker] == tied_base.value.weights[ticker]


def test_efficient_frontier_monotonicity() -> None:
    returns = _load_sample_returns()
    optimizer = WassersteinDROCVaROptimizer()
    risk_levels = [0.24, 0.25, 0.30, 0.40, 0.60, 1.00]

    objectives: list[float] = []
    for risk_level in risk_levels:
        res = optimizer.optimize(
            returns,
            OptimizationConstraints(risk_level=risk_level, max_weight=0.15),
        )
        assert isinstance(res, Ok)
        obj = _worst_case_expected_daily_return(
            returns,
            dict(res.value.weights),
            optimizer.epsilon_multiplier,
        )
        objectives.append(obj)

    for prev_obj, next_obj in itertools.pairwise(objectives):
        assert next_obj >= prev_obj - 1e-7


def test_edge_cases_zero_epsilon_single_asset_zero_vol_and_exact_cap() -> None:
    dates = [f"2024-01-{day:02d}" for day in range(1, 21)]

    # 1. epsilon_multiplier == 0.0 (pure Rockafellar-Uryasev empirical CVaR LP)
    sample_returns = _load_sample_returns()
    pure_cvar_opt = WassersteinDROCVaROptimizer(epsilon_multiplier=0.0)
    res_pure = pure_cvar_opt.optimize(
        sample_returns,
        OptimizationConstraints(risk_level=0.25, max_weight=0.15),
    )
    assert isinstance(res_pure, Ok)
    assert pure_cvar_opt.compute_worst_case_cvar(sample_returns, res_pure.value.weights) <= (
        0.25 + 1e-4
    )

    # 2. Single-asset universe (feasible and infeasible)
    single_rows = [[0.01 if i % 3 else -0.02] for i in range(20)]
    single_res = ReturnsMatrix.create(dates=dates, tickers=["ONLY"], returns=single_rows)
    assert isinstance(single_res, Ok)
    single = single_res.value
    opt = WassersteinDROCVaROptimizer()

    res_single_ok = opt.optimize(single, OptimizationConstraints(risk_level=1.0, max_weight=1.0))
    assert isinstance(res_single_ok, Ok)
    assert res_single_ok.value.weights["ONLY"] == 1.0

    res_single_err = opt.optimize(single, OptimizationConstraints(risk_level=0.01, max_weight=1.0))
    assert isinstance(res_single_err, Err)
    assert res_single_err.error.code == "risk_level_infeasible"

    # 3. Zero-volatility assets (all returns identically 0.0 -> epsilon = 0.0)
    zero_rows = [[0.0, 0.0, 0.0] for _ in range(20)]
    zero_res = ReturnsMatrix.create(dates=dates, tickers=["A", "B", "C"], returns=zero_rows)
    assert isinstance(zero_res, Ok)
    res_zero = opt.optimize(
        zero_res.value, OptimizationConstraints(risk_level=0.05, max_weight=0.5)
    )
    assert isinstance(res_zero, Ok)
    assert math.isclose(sum(res_zero.value.weights.values()), 1.0, abs_tol=1e-6)
    assert opt.compute_worst_case_cvar(zero_res.value, res_zero.value.weights) == 0.0

    # 4. Exact boundary N * max_weight == 1.0 (unique feasible point 1/N)
    exact_rows = [
        [0.005, -0.002, 0.003, 0.001] if i % 2 == 0 else [-0.004, 0.003, -0.001, 0.0]
        for i in range(20)
    ]
    exact_res = ReturnsMatrix.create(dates=dates, tickers=["A", "B", "C", "D"], returns=exact_rows)
    assert isinstance(exact_res, Ok)
    res_exact = opt.optimize(
        exact_res.value,
        OptimizationConstraints(risk_level=1.0, max_weight=0.25),
    )
    assert isinstance(res_exact, Ok)
    for weight in res_exact.value.weights.values():
        assert math.isclose(weight, 0.25, abs_tol=1e-6)


def test_compute_worst_case_cvar_rejects_mismatched_tickers() -> None:
    returns = _load_sample_returns()
    optimizer = WassersteinDROCVaROptimizer()

    with pytest.raises(ValueError, match="weights keys"):
        optimizer.compute_worst_case_cvar(returns, {"UNKNOWN": 1.0})


def test_sparse_lp_scales_to_50_assets_by_500_days() -> None:
    rng = np.random.default_rng(42)
    n_obs, n_assets = 500, 50
    raw = rng.normal(loc=0.0004, scale=0.012, size=(n_obs, n_assets))
    start_date = datetime.date(2022, 1, 1)
    dates = [(start_date + datetime.timedelta(days=i)).isoformat() for i in range(n_obs)]
    tickers = [f"ETF_{i:02d}" for i in range(n_assets)]
    matrix_res = ReturnsMatrix.create(dates=dates, tickers=tickers, returns=raw.tolist())
    assert isinstance(matrix_res, Ok)

    optimizer = WassersteinDROCVaROptimizer()
    result = optimizer.optimize(
        matrix_res.value,
        OptimizationConstraints(risk_level=0.35, max_weight=0.10),
    )

    assert isinstance(result, Ok)
    weights = result.value.weights
    assert math.isclose(sum(weights.values()), 1.0, abs_tol=1e-6)
    assert all(math.isfinite(v) and 0.0 <= v <= 0.10 + 1e-6 for v in weights.values())
    assert optimizer.compute_worst_case_cvar(matrix_res.value, weights) <= 0.35 + 1e-4


def test_solver_time_limit_is_forwarded_and_status_1_returns_clean_err(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    returns = _load_sample_returns()
    optimizer = WassersteinDROCVaROptimizer(time_limit_seconds=1.25)
    constraints = OptimizationConstraints(risk_level=0.5, max_weight=0.15)
    seen_options: list[dict[str, Any] | None] = []

    def _fake_primary_timeout(*_args: Any, **kwargs: Any) -> OptimizeResult:
        seen_options.append(kwargs.get("options"))
        return OptimizeResult(status=1, success=False, x=None, fun=None, message="time limit")

    monkeypatch.setattr(opt_mod, "linprog", _fake_primary_timeout)
    primary_res = optimizer.optimize(returns, constraints)

    assert isinstance(primary_res, Err)
    assert isinstance(primary_res.error, SolverTimeoutError)
    assert primary_res.error.code == "solver_time_limit_exceeded"
    assert primary_res.error.details == {"time_limit_seconds": 1.25}
    assert len(seen_options) == 1
    assert seen_options[0] is not None
    assert seen_options[0]["time_limit"] == 1.25

    # Companion min-CVaR LP receives remaining shared time budget (not a fresh 1.25s)
    seen_options.clear()
    clock_values = iter([100.0, 100.80])
    monkeypatch.setattr(opt_mod.time, "monotonic", lambda: next(clock_values))
    call_count = 0

    def _fake_companion_timeout(*_args: Any, **kwargs: Any) -> OptimizeResult:
        nonlocal call_count
        call_count += 1
        seen_options.append(kwargs.get("options"))
        if call_count == 1:
            return OptimizeResult(status=2, success=False, x=None, fun=None, message="infeasible")
        return OptimizeResult(status=1, success=False, x=None, fun=None, message="time limit")

    monkeypatch.setattr(opt_mod, "linprog", _fake_companion_timeout)
    companion_res = optimizer.optimize(returns, constraints)

    assert isinstance(companion_res, Err)
    assert isinstance(companion_res.error, SolverTimeoutError)
    assert companion_res.error.code == "solver_time_limit_exceeded"
    assert companion_res.error.details == {"time_limit_seconds": 1.25}
    assert len(seen_options) == 2
    assert seen_options[0] is not None
    assert seen_options[1] is not None
    assert seen_options[0]["time_limit"] == 1.25
    assert seen_options[1]["time_limit"] == pytest.approx(0.45)

    # Exhausted budget (remaining <= 0.05s) aborts immediately without invoking companion LP
    seen_options.clear()
    exhausted_clock = iter([200.0, 201.22])
    monkeypatch.setattr(opt_mod.time, "monotonic", lambda: next(exhausted_clock))
    exhausted_calls = 0

    def _fake_infeasible_exhausted(*_args: Any, **kwargs: Any) -> OptimizeResult:
        nonlocal exhausted_calls
        exhausted_calls += 1
        seen_options.append(kwargs.get("options"))
        return OptimizeResult(status=2, success=False, x=None, fun=None, message="infeasible")

    monkeypatch.setattr(opt_mod, "linprog", _fake_infeasible_exhausted)
    exhausted_res = optimizer.optimize(returns, constraints)

    assert isinstance(exhausted_res, Err)
    assert isinstance(exhausted_res.error, SolverTimeoutError)
    assert exhausted_res.error.code == "solver_time_limit_exceeded"
    assert exhausted_calls == 1


def test_tiny_scale_returns_never_bypass_relative_risk_budget() -> None:
    dates = [f"2024-01-{day:02d}" for day in range(1, 21)]
    # Returns at ~1e-10 scale whose minimum annualized worst-case CVaR is ~1.87e-9 >> 1e-12
    tiny_rows = [
        [-7.786e-11, -7.786e-11] if idx % 2 == 0 else [7.786e-11, 7.786e-11] for idx in range(20)
    ]
    tiny_matrix_res = ReturnsMatrix.create(dates=dates, tickers=["A", "B"], returns=tiny_rows)
    assert isinstance(tiny_matrix_res, Ok)
    tiny_matrix = tiny_matrix_res.value

    optimizer = WassersteinDROCVaROptimizer()
    realized_equal = optimizer.compute_worst_case_cvar(tiny_matrix, {"A": 0.5, "B": 0.5})
    assert realized_equal == pytest.approx(1.87e-9, rel=1e-2)

    infeasible_tiny = OptimizationConstraints(risk_level=1e-12, max_weight=1.0)
    res_infeasible = optimizer.optimize(tiny_matrix, infeasible_tiny)
    assert isinstance(res_infeasible, Err)
    assert isinstance(res_infeasible.error, InfeasiblePortfolioError)
    assert res_infeasible.error.code == "risk_level_infeasible"
    min_risk = res_infeasible.error.details["min_achievable_risk"]
    assert isinstance(min_risk, float)
    assert min_risk > 1e-9

    # Direct post-solve verifier must also reject 1.87e-9 realized CVaR at risk_level=1e-12
    with pytest.raises(RuntimeError, match="Post-solve risk verification failed"):
        optimizer._verify_solution(tiny_matrix, infeasible_tiny, {"A": 0.5, "B": 0.5})

    # Mixed-scale universe (one tiny-vol asset ~5e-11 and one normal-vol asset ~1e-2)
    mixed_rows = [[-5e-11, -0.01] if idx % 2 == 0 else [5e-11, 0.01] for idx in range(20)]
    mixed_res = ReturnsMatrix.create(dates=dates, tickers=["TINY", "NORMAL"], returns=mixed_rows)
    assert isinstance(mixed_res, Ok)
    mixed_opt = optimizer.optimize(mixed_res.value, infeasible_tiny)
    assert isinstance(mixed_opt, Err)
    assert mixed_opt.error.code == "risk_level_infeasible"

    # Feasible tiny-scale risk budget still solves cleanly and respects relative risk ceiling
    feasible_tiny = OptimizationConstraints(risk_level=5e-9, max_weight=1.0)
    res_feasible = optimizer.optimize(tiny_matrix, feasible_tiny)
    assert isinstance(res_feasible, Ok)
    achieved = optimizer.compute_worst_case_cvar(tiny_matrix, res_feasible.value.weights)
    assert achieved <= 5e-9 * (1.0 + 1e-4)


def test_unexpected_highs_status_raises_loud_runtime_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    returns = _load_sample_returns()
    optimizer = WassersteinDROCVaROptimizer()
    constraints = OptimizationConstraints(risk_level=0.5, max_weight=0.15)

    # 1. Main LP returns unexpected status (e.g. status=4 numerical difficulty)
    def _fake_bad_main(*_args: Any, **_kwargs: Any) -> OptimizeResult:
        return OptimizeResult(status=4, success=False, x=None, fun=None, message="numerical error")

    monkeypatch.setattr(opt_mod, "linprog", _fake_bad_main)
    with pytest.raises(RuntimeError, match="unexpected status 4"):
        optimizer.optimize(returns, constraints)

    # 2. Main LP infeasible (status=2), companion min-CVaR LP unexpectedly fails
    call_count = 0

    def _fake_bad_companion(*_args: Any, **_kwargs: Any) -> OptimizeResult:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return OptimizeResult(status=2, success=False, x=None, fun=None, message="infeasible")
        return OptimizeResult(status=4, success=False, x=None, fun=None, message="companion error")

    monkeypatch.setattr(opt_mod, "linprog", _fake_bad_companion)
    with pytest.raises(RuntimeError, match="companion min-CVaR"):
        optimizer.optimize(returns, constraints)


def test_post_solve_cleanup_and_verification_fail_closed() -> None:
    # Cleanup normalization branches
    # 1. Dust removed -> delta > 0 redistributed into active headroom
    cleaned_pos = opt_mod._clean_and_normalize_weights(
        np.array([0.5, 0.5 - 1e-8, 1e-13], dtype=np.float64),
        max_weight=0.6,
    )
    assert cleaned_pos[2] == 0.0
    assert math.isclose(float(np.sum(cleaned_pos)), 1.0, abs_tol=1e-12)
    assert float(np.max(cleaned_pos)) <= 0.6

    # 2. Active weights at cap -> delta > 0 falls back to all headroom
    cleaned_cap = opt_mod._clean_and_normalize_weights(
        np.array([0.4, 0.4, 0.0], dtype=np.float64),
        max_weight=0.4,
    )
    assert math.isclose(float(np.sum(cleaned_cap)), 1.0, abs_tol=1e-12)
    assert float(np.max(cleaned_cap)) <= 0.4 + 1e-12
    assert math.isclose(float(cleaned_cap[2]), 0.2, abs_tol=1e-12)

    # 3. Slight overshoot sum > 1.0 -> delta < 0 scaled down
    cleaned_neg = opt_mod._clean_and_normalize_weights(
        np.array([0.5 + 1e-8, 0.5 + 1e-8, 0.0], dtype=np.float64),
        max_weight=0.6,
    )
    assert cleaned_neg[2] == 0.0
    assert math.isclose(float(np.sum(cleaned_neg)), 1.0, abs_tol=1e-12)

    # 4. Risk-guarded fallback when dust redistribution would exceed risk ceiling
    raw_near_cap = np.array([0.4, 0.4, 0.2 - 5e-13, 5e-13], dtype=np.float64)
    fallback = opt_mod._clean_and_normalize_weights(
        raw_near_cap,
        max_weight=0.4,
        risk_evaluator=lambda w: 0.99 if w[3] == 0.0 else 0.20,
        max_risk=0.25,
    )
    assert fallback[3] > 0.0
    assert math.isclose(float(np.sum(fallback)), 1.0, abs_tol=1e-12)
    assert float(np.max(fallback)) <= 0.4

    # Direct checks on _clamp_and_renormalize_weights branches
    clamped_scaled = opt_mod._clamp_and_renormalize_weights(
        np.array([0.5 - 1e-8, 0.5 - 1e-8], dtype=np.float64),
        max_weight=0.6,
    )
    assert math.isclose(float(np.sum(clamped_scaled)), 1.0, abs_tol=1e-12)
    clamped_at_cap = opt_mod._clamp_and_renormalize_weights(
        np.array([0.5, 0.45], dtype=np.float64),
        max_weight=0.5,
    )
    assert np.allclose(clamped_at_cap, np.array([0.5, 0.45]))
    with pytest.raises(RuntimeError, match="zero total"):
        opt_mod._clamp_and_renormalize_weights(np.array([0.0, 0.0]), max_weight=1.0)

    # 5. Loud RuntimeError on corrupted solver outputs
    with pytest.raises(RuntimeError, match="non-finite"):
        opt_mod._clean_and_normalize_weights(np.array([math.nan, 1.0]), max_weight=1.0)
    with pytest.raises(RuntimeError, match="outside allowed box bounds"):
        opt_mod._clean_and_normalize_weights(np.array([-0.01, 1.01]), max_weight=1.0)
    with pytest.raises(RuntimeError, match="zero total"):
        opt_mod._clean_and_normalize_weights(np.array([0.0, 0.0]), max_weight=1.0)
    with pytest.raises(RuntimeError, match="Unable to normalize"):
        opt_mod._clean_and_normalize_weights(np.array([0.4, 0.4]), max_weight=0.4)

    # 5. Loud RuntimeError on independent post-solve verifier checks
    returns = _load_sample_returns()
    optimizer = WassersteinDROCVaROptimizer()
    constraints = OptimizationConstraints(risk_level=0.05, max_weight=0.15)
    equal_weights = {t: 1.0 / returns.num_assets for t in returns.tickers}

    with pytest.raises(RuntimeError, match="Post-solve risk verification failed"):
        optimizer._verify_solution(returns, constraints, equal_weights)

    bad_sum = dict(equal_weights)
    bad_sum[returns.tickers[0]] = 0.0
    with pytest.raises(RuntimeError, match="Post-solve budget check failed"):
        optimizer._verify_solution(returns, OptimizationConstraints(1.0, 0.5), bad_sum)

    bad_bound = {t: 0.0 for t in returns.tickers}
    bad_bound[returns.tickers[0]] = 1.0
    with pytest.raises(RuntimeError, match="Post-solve bound check failed"):
        optimizer._verify_solution(returns, OptimizationConstraints(1.0, 0.15), bad_bound)


@st.composite
def _random_optimization_problem(
    draw: st.DrawFn,
) -> tuple[ReturnsMatrix, OptimizationConstraints]:
    n_assets = draw(st.integers(min_value=2, max_value=8))
    n_obs = draw(st.integers(min_value=12, max_value=45))
    seed = draw(st.integers(min_value=0, max_value=2**31 - 1))

    rng = np.random.default_rng(seed)
    scales = rng.uniform(0.002, 0.03, size=n_assets)
    means = rng.uniform(-0.002, 0.003, size=n_assets)
    data = rng.normal(loc=means, scale=scales, size=(n_obs, n_assets))

    dates = [f"2024-{idx:03d}" for idx in range(n_obs)]
    tickers = [f"ASSET_{idx}" for idx in range(n_assets)]
    matrix_res = ReturnsMatrix.create(dates=dates, tickers=tickers, returns=data.tolist())
    assert isinstance(matrix_res, Ok)

    risk_level = draw(
        st.floats(min_value=0.02, max_value=1.5, allow_nan=False, allow_infinity=False)
    )
    max_weight = draw(
        st.floats(min_value=0.05, max_value=1.0, allow_nan=False, allow_infinity=False)
    )
    constraints = OptimizationConstraints(risk_level=risk_level, max_weight=max_weight)
    return matrix_res.value, constraints


@settings(max_examples=40, deadline=None)
@given(problem=_random_optimization_problem())
def test_hypothesis_mathematical_invariants_universal(
    problem: tuple[ReturnsMatrix, OptimizationConstraints],
) -> None:
    returns, constraints = problem
    optimizer = WassersteinDROCVaROptimizer()

    result = optimizer.optimize(returns, constraints)

    if returns.num_assets * constraints.max_weight < 1.0 - 1e-12:
        assert isinstance(result, Err)
        assert isinstance(result.error, InfeasiblePortfolioError)
        assert result.error.code == "infeasible_max_weight"
        return

    match result:
        case Ok(portfolio):
            weights = portfolio.weights
            assert tuple(weights.keys()) == returns.tickers
            assert math.isclose(sum(weights.values()), 1.0, abs_tol=1e-6)
            for weight in weights.values():
                assert math.isfinite(weight)
                assert 0.0 <= weight <= constraints.max_weight + 1e-6

            wc_cvar = optimizer.compute_worst_case_cvar(returns, weights)
            assert math.isfinite(wc_cvar)
            assert wc_cvar <= constraints.risk_level + 1e-4
        case Err(error):
            assert isinstance(error, InfeasiblePortfolioError)
            assert error.code == "risk_level_infeasible"
            min_risk = error.details["min_achievable_risk"]
            assert isinstance(min_risk, float)
            assert min_risk >= constraints.risk_level - 1e-4
