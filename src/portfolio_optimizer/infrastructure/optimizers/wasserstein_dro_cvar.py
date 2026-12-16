import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import sparse
from scipy.optimize import linprog

from portfolio_optimizer.domain.errors import InfeasiblePortfolioError, SolverTimeoutError
from portfolio_optimizer.domain.models import (
    OptimalPortfolio,
    OptimizationConstraints,
    ReturnsMatrix,
)
from portfolio_optimizer.domain.result import DomainResult, Err

_SIMPLEX_FEASIBILITY_TOL = 1e-12
_WEIGHT_DUST_THRESHOLD = 1e-12
_NORMALIZATION_TOL = 1e-12
_SOLVER_BOUND_TOL = 1e-6
_WEIGHT_SUM_VERIFY_TOL = 1e-6
_MAX_RISK_VERIFY_TOL = 1e-4
_MIN_RISK_VERIFY_TOL = 1e-15
_REL_RISK_VERIFY_TOL = 1e-4
_SCALING_THRESHOLD = 1e-3
_MAX_SCALED_RETURN = 1e8
_MIN_COMPANION_TIME_BUDGET_SECONDS = 0.05
_HIGHS_FEASIBILITY_TOL = 1e-10

_HIGHS_STATUS_OPTIMAL = 0
_HIGHS_STATUS_TIME_LIMIT = 1
_HIGHS_STATUS_INFEASIBLE = 2


def _compute_empirical_cvar(losses: NDArray[np.float64], alpha: float) -> float:
    n_obs = int(losses.shape[0])
    tail_mass = (1.0 - alpha) * n_obs
    sorted_desc = np.sort(losses)[::-1]
    whole = math.floor(tail_mass)
    frac = tail_mass - whole
    tail_sum = float(np.sum(sorted_desc[:whole]))
    if frac > 0.0 and whole < n_obs:
        tail_sum += frac * float(sorted_desc[whole])
    return tail_sum / tail_mass


def _canonical_order(tickers: tuple[str, ...]) -> list[int]:
    return sorted(range(len(tickers)), key=lambda idx: tickers[idx])


def _compute_risk_verify_tol(risk_level: float, trading_days_per_year: int) -> float:
    risk_limit_daily = risk_level / math.sqrt(trading_days_per_year)
    return min(
        _MAX_RISK_VERIFY_TOL,
        max(_MIN_RISK_VERIFY_TOL, _REL_RISK_VERIFY_TOL * risk_limit_daily),
    )


def _format_risk_value(value: float) -> float:
    if value == 0.0 or abs(value) >= _SCALING_THRESHOLD:
        return round(value, 6)
    return float(f"{value:.6g}")


def _compute_lp_scale(
    r_mat: NDArray[np.float64],
    cvar_ceiling_daily: float,
) -> float:
    max_abs_return = float(np.max(np.abs(r_mat)))
    if max_abs_return == 0.0:
        return 1.0
    problem_scale = min(max_abs_return, cvar_ceiling_daily)
    if problem_scale >= _SCALING_THRESHOLD:
        return 1.0
    return min(1.0 / problem_scale, _MAX_SCALED_RETURN / max_abs_return)


def _clamp_and_renormalize_weights(
    raw_weights: NDArray[np.float64],
    max_weight: float,
) -> NDArray[np.float64]:
    clamped = np.clip(raw_weights, 0.0, max_weight)
    total = float(np.sum(clamped))
    if total <= 0.0:
        raise RuntimeError("LP solver returned zero total portfolio weight")
    if abs(total - 1.0) > _NORMALIZATION_TOL:
        scaled = clamped / total
        if float(np.max(scaled)) <= max_weight + _SOLVER_BOUND_TOL:
            return np.minimum(scaled, max_weight)
    return clamped


def _clean_and_normalize_weights(
    raw_weights: NDArray[np.float64],
    max_weight: float,
    *,
    risk_evaluator: Callable[[NDArray[np.float64]], float] | None = None,
    max_risk: float | None = None,
) -> NDArray[np.float64]:
    if not np.all(np.isfinite(raw_weights)):
        raise RuntimeError("LP solver returned non-finite portfolio weights")

    if (
        float(np.min(raw_weights)) < -_SOLVER_BOUND_TOL
        or float(np.max(raw_weights)) > max_weight + _SOLVER_BOUND_TOL
    ):
        raise RuntimeError("LP solver returned weights outside allowed box bounds")

    weights = np.where(raw_weights < _WEIGHT_DUST_THRESHOLD, 0.0, raw_weights)
    weights = np.minimum(weights, max_weight)

    total = float(np.sum(weights))
    if total <= 0.0:
        raise RuntimeError("LP solver returned zero total portfolio weight")

    if abs(total - 1.0) > _NORMALIZATION_TOL:
        delta = 1.0 - total
        if delta > 0.0:
            active_headroom = np.where(weights > 0.0, np.maximum(max_weight - weights, 0.0), 0.0)
            active_headroom_sum = float(np.sum(active_headroom))
            if active_headroom_sum >= delta:
                weights = weights + delta * (active_headroom / active_headroom_sum)
            else:
                all_headroom = np.maximum(max_weight - weights, 0.0)
                all_headroom_sum = float(np.sum(all_headroom))
                if all_headroom_sum <= 0.0:
                    raise RuntimeError("Unable to normalize weights within max_weight cap")
                weights = weights + delta * (all_headroom / all_headroom_sum)
        else:
            weights = weights / total

    if risk_evaluator is not None and max_risk is not None:
        candidate_risk = risk_evaluator(weights)
        if not math.isfinite(candidate_risk) or candidate_risk > max_risk:
            return _clamp_and_renormalize_weights(raw_weights, max_weight)

    return weights


@dataclass(frozen=True)
class WassersteinDROCVaROptimizer:
    alpha: float = 0.95
    epsilon_multiplier: float = 0.05
    trading_days_per_year: int = 252
    time_limit_seconds: float = 5.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.alpha, bool)
            or not math.isfinite(self.alpha)
            or not (0.0 < self.alpha < 1.0)
        ):
            raise ValueError("alpha must be a finite float strictly between 0 and 1")
        if (
            isinstance(self.epsilon_multiplier, bool)
            or not math.isfinite(self.epsilon_multiplier)
            or self.epsilon_multiplier < 0.0
        ):
            raise ValueError("epsilon_multiplier must be a finite non-negative float")
        if isinstance(self.trading_days_per_year, bool) or self.trading_days_per_year <= 0:
            raise ValueError("trading_days_per_year must be a positive integer")
        if (
            isinstance(self.time_limit_seconds, bool)
            or not math.isfinite(self.time_limit_seconds)
            or self.time_limit_seconds <= 0.0
        ):
            raise ValueError("time_limit_seconds must be a finite positive float")

    def _evaluate_canonical_cvar(
        self,
        r_mat: NDArray[np.float64],
        w_vec: NDArray[np.float64],
        epsilon: float,
    ) -> float:
        losses = -(r_mat @ w_vec)
        emp_cvar_daily = _compute_empirical_cvar(losses, alpha=self.alpha)
        linf_norm = float(np.max(np.abs(w_vec)))
        wc_cvar_daily = emp_cvar_daily + (epsilon / (1.0 - self.alpha)) * linf_norm
        return wc_cvar_daily * math.sqrt(self.trading_days_per_year)

    def compute_worst_case_cvar(
        self,
        returns: ReturnsMatrix,
        weights: Mapping[str, float],
    ) -> float:
        if set(weights.keys()) != set(returns.tickers):
            raise ValueError("weights keys must match returns.tickers exactly")

        canonical_indices = _canonical_order(returns.tickers)
        raw_matrix = np.asarray(returns.returns, dtype=np.float64)
        r_mat = raw_matrix[:, canonical_indices]
        w_vec = np.array(
            [float(weights[returns.tickers[idx]]) for idx in canonical_indices],
            dtype=np.float64,
        )

        asset_vols = np.std(r_mat, axis=0, ddof=1)
        median_daily_vol = float(np.median(asset_vols))
        epsilon = self.epsilon_multiplier * median_daily_vol
        return self._evaluate_canonical_cvar(r_mat, w_vec, epsilon)

    def optimize(
        self,
        returns: ReturnsMatrix,
        constraints: OptimizationConstraints,
    ) -> DomainResult[OptimalPortfolio]:
        n_assets = returns.num_assets
        n_obs = returns.num_observations

        if n_assets * constraints.max_weight < 1.0 - _SIMPLEX_FEASIBILITY_TOL:
            return Err(
                InfeasiblePortfolioError(
                    code="infeasible_max_weight",
                    details={
                        "asset_count": n_assets,
                        "max_weight": constraints.max_weight,
                        "max_total_weight": round(n_assets * constraints.max_weight, 6),
                    },
                )
            )

        canonical_indices = _canonical_order(returns.tickers)
        raw_matrix = np.asarray(returns.returns, dtype=np.float64)
        r_mat = raw_matrix[:, canonical_indices]

        mu = np.mean(r_mat, axis=0)
        asset_vols = np.std(r_mat, axis=0, ddof=1)
        median_daily_vol = float(np.median(asset_vols))
        epsilon = self.epsilon_multiplier * median_daily_vol

        sqrt_trading_days = math.sqrt(self.trading_days_per_year)
        cvar_ceiling_daily = constraints.risk_level / sqrt_trading_days
        lp_scale = _compute_lp_scale(r_mat, cvar_ceiling_daily)
        r_scaled = r_mat * lp_scale if lp_scale != 1.0 else r_mat
        mu_scaled = mu * lp_scale
        epsilon_scaled = epsilon * lp_scale
        cvar_ceiling_scaled = cvar_ceiling_daily * lp_scale
        inv_tail = 1.0 / ((1.0 - self.alpha) * n_obs)

        # LP decision vector: x = [w_0..w_{N-1}, tau, u_0..u_{T-1}, m]
        tau_idx = n_assets
        u_start = n_assets + 1
        u_end = u_start + n_obs
        m_idx = u_end
        n_vars = m_idx + 1

        # Block 1: -R w - tau - u <= 0
        a_scen = sparse.hstack(
            [
                sparse.csc_matrix(-r_scaled),
                sparse.csc_matrix(-np.ones((n_obs, 1), dtype=np.float64)),
                -sparse.eye(n_obs, format="csc", dtype=np.float64),
                sparse.csc_matrix((n_obs, 1), dtype=np.float64),
            ],
            format="csc",
        )
        # Block 2: w_i - m <= 0
        a_inf = sparse.hstack(
            [
                sparse.eye(n_assets, format="csc", dtype=np.float64),
                sparse.csc_matrix((n_assets, 1 + n_obs), dtype=np.float64),
                sparse.csc_matrix(-np.ones((n_assets, 1), dtype=np.float64)),
            ],
            format="csc",
        )
        # Block 3: tau + inv_tail * sum(u) + (epsilon / (1 - alpha)) * m <= cvar_ceiling_daily
        a_cvar = sparse.hstack(
            [
                sparse.csc_matrix((1, n_assets), dtype=np.float64),
                sparse.csc_matrix([[1.0]], dtype=np.float64),
                sparse.csc_matrix(np.full((1, n_obs), inv_tail, dtype=np.float64)),
                sparse.csc_matrix([[epsilon_scaled / (1.0 - self.alpha)]], dtype=np.float64),
            ],
            format="csc",
        )
        a_ub_core = sparse.vstack([a_scen, a_inf], format="csc").tocsc()
        a_ub = sparse.vstack([a_ub_core, a_cvar], format="csc").tocsc()
        b_ub_core = np.zeros(n_obs + n_assets, dtype=np.float64)
        b_ub = np.append(b_ub_core, cvar_ceiling_scaled)

        # Budget equality: sum(w) = 1.0
        a_eq = sparse.hstack(
            [
                sparse.csc_matrix(np.ones((1, n_assets), dtype=np.float64)),
                sparse.csc_matrix((1, n_vars - n_assets), dtype=np.float64),
            ],
            format="csc",
        ).tocsc()
        b_eq = np.array([1.0], dtype=np.float64)

        # Objective: minimize -mu @ w + epsilon * m
        c_main = np.zeros(n_vars, dtype=np.float64)
        c_main[:n_assets] = -mu_scaled
        c_main[m_idx] = epsilon_scaled

        bounds: Sequence[tuple[float | None, float | None]] = (
            [(0.0, constraints.max_weight)] * n_assets
            + [(None, None)]
            + [(0.0, None)] * n_obs
            + [(0.0, constraints.max_weight)]
        )

        deadline = time.monotonic() + self.time_limit_seconds
        res = linprog(
            c=c_main,
            A_ub=a_ub,
            b_ub=b_ub,
            A_eq=a_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
            options={
                "time_limit": self.time_limit_seconds,
                "primal_feasibility_tolerance": _HIGHS_FEASIBILITY_TOL,
                "dual_feasibility_tolerance": _HIGHS_FEASIBILITY_TOL,
            },
        )

        if res.status == _HIGHS_STATUS_TIME_LIMIT:
            return Err(
                SolverTimeoutError(
                    code="solver_time_limit_exceeded",
                    details={"time_limit_seconds": self.time_limit_seconds},
                )
            )

        if res.status == _HIGHS_STATUS_INFEASIBLE:
            remaining = deadline - time.monotonic()
            if remaining <= _MIN_COMPANION_TIME_BUDGET_SECONDS:
                return Err(
                    SolverTimeoutError(
                        code="solver_time_limit_exceeded",
                        details={"time_limit_seconds": self.time_limit_seconds},
                    )
                )
            min_achievable_risk = self._solve_min_worst_case_cvar(
                a_ub_without_cvar=a_ub_core,
                b_ub_without_cvar=b_ub_core,
                a_eq=a_eq,
                b_eq=b_eq,
                bounds=bounds,
                n_vars=n_vars,
                tau_idx=tau_idx,
                u_start=u_start,
                u_end=u_end,
                m_idx=m_idx,
                inv_tail=inv_tail,
                epsilon_scaled=epsilon_scaled,
                lp_scale=lp_scale,
                sqrt_trading_days=sqrt_trading_days,
                time_limit_seconds=remaining,
            )
            if min_achievable_risk is None:
                return Err(
                    SolverTimeoutError(
                        code="solver_time_limit_exceeded",
                        details={"time_limit_seconds": self.time_limit_seconds},
                    )
                )
            return Err(
                InfeasiblePortfolioError(
                    code="risk_level_infeasible",
                    details={
                        "requested_risk_level": constraints.risk_level,
                        "min_achievable_risk": _format_risk_value(min_achievable_risk),
                        "risk_metric": f"annualized_wasserstein_cvar_{round(self.alpha * 100)}",
                    },
                )
            )

        if res.status != _HIGHS_STATUS_OPTIMAL or res.x is None:
            raise RuntimeError(
                f"HiGHS solver failed with unexpected status {res.status}: {res.message}"
            )

        risk_tol = _compute_risk_verify_tol(constraints.risk_level, self.trading_days_per_year)
        raw_weights = np.asarray(res.x[:n_assets], dtype=np.float64)
        canonical_weights = _clean_and_normalize_weights(
            raw_weights,
            constraints.max_weight,
            risk_evaluator=lambda w: self._evaluate_canonical_cvar(r_mat, w, epsilon),
            max_risk=constraints.risk_level + risk_tol,
        )

        weight_by_ticker = {
            returns.tickers[orig_idx]: float(canonical_weights[pos])
            for pos, orig_idx in enumerate(canonical_indices)
        }
        ordered_weights = {ticker: weight_by_ticker[ticker] for ticker in returns.tickers}

        self._verify_solution(returns, constraints, ordered_weights)
        return OptimalPortfolio.create(ordered_weights)

    def _solve_min_worst_case_cvar(
        self,
        *,
        a_ub_without_cvar: sparse.csc_matrix | sparse.csc_array,
        b_ub_without_cvar: NDArray[np.float64],
        a_eq: sparse.csc_matrix | sparse.csc_array,
        b_eq: NDArray[np.float64],
        bounds: Sequence[tuple[float | None, float | None]],
        n_vars: int,
        tau_idx: int,
        u_start: int,
        u_end: int,
        m_idx: int,
        inv_tail: float,
        epsilon_scaled: float,
        lp_scale: float,
        sqrt_trading_days: float,
        time_limit_seconds: float,
    ) -> float | None:
        c_min = np.zeros(n_vars, dtype=np.float64)
        c_min[tau_idx] = 1.0
        c_min[u_start:u_end] = inv_tail
        c_min[m_idx] = epsilon_scaled / (1.0 - self.alpha)

        res_min = linprog(
            c=c_min,
            A_ub=a_ub_without_cvar,
            b_ub=b_ub_without_cvar,
            A_eq=a_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
            options={
                "time_limit": time_limit_seconds,
                "primal_feasibility_tolerance": _HIGHS_FEASIBILITY_TOL,
                "dual_feasibility_tolerance": _HIGHS_FEASIBILITY_TOL,
            },
        )
        if res_min.status == _HIGHS_STATUS_TIME_LIMIT:
            return None
        if (
            res_min.status != _HIGHS_STATUS_OPTIMAL
            or res_min.fun is None
            or not math.isfinite(float(res_min.fun))
        ):
            raise RuntimeError(
                f"HiGHS companion min-CVaR solver failed with status {res_min.status}: "
                f"{res_min.message}"
            )
        return (float(res_min.fun) / lp_scale) * sqrt_trading_days

    def _verify_solution(
        self,
        returns: ReturnsMatrix,
        constraints: OptimizationConstraints,
        weights: Mapping[str, float],
    ) -> None:
        total = sum(weights.values())
        if not math.isfinite(total) or abs(total - 1.0) > _WEIGHT_SUM_VERIFY_TOL:
            raise RuntimeError(f"Post-solve budget check failed: sum(w)={total}")

        for ticker, weight in weights.items():
            if (
                not math.isfinite(weight)
                or weight < 0.0
                or weight > constraints.max_weight + _SOLVER_BOUND_TOL
            ):
                raise RuntimeError(
                    f"Post-solve bound check failed for {ticker}: w={weight}, "
                    f"max_weight={constraints.max_weight}"
                )

        risk_tol = _compute_risk_verify_tol(constraints.risk_level, self.trading_days_per_year)
        independent_cvar = self.compute_worst_case_cvar(returns, weights)
        if (
            not math.isfinite(independent_cvar)
            or independent_cvar > constraints.risk_level + risk_tol
        ):
            raise RuntimeError(
                f"Post-solve risk verification failed: worst-case CVaR {independent_cvar:.6e} "
                f"exceeds risk_level {constraints.risk_level:.6e} (tol={risk_tol:.6e})"
            )
