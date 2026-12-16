from __future__ import annotations

import csv
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from scipy import sparse
from scipy.cluster.hierarchy import ClusterNode, linkage, to_tree
from scipy.optimize import OptimizeResult, linprog, minimize
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf

TRADING_DAYS_PER_YEAR = 252
SQRT_TRADING_DAYS = math.sqrt(TRADING_DAYS_PER_YEAR)
DEFAULT_CVAR_ALPHA = 0.95
GAUSSIAN_CVAR95_OVER_VOL = 2.0627128075074257
DEFAULT_L2_PENALTY_ANN = 0.005
DEFAULT_EPSILON_MULTIPLIER = 0.05
FEASIBILITY_TOL = 1e-6


@dataclass(frozen=True)
class ModelOutput:
    model_name: str
    weights: np.ndarray | None
    status: Literal["optimal", "infeasible"]
    solve_ms: float
    in_sample_vol_ann: float | None
    in_sample_cvar95_ann: float | None
    min_achievable_risk: float | None
    ex_ante_risk: float | None = None
    risk_metric: Literal["vol_ann", "cvar95_ann", "worst_case_cvar95_ann"] = "vol_ann"
    exceeds_risk_level: bool = False


def load_returns_csv(path: Path) -> tuple[list[str], list[str], np.ndarray]:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        tickers = [col.strip() for col in header[1:]]
        dates: list[str] = []
        rows: list[list[float]] = []
        for row_idx, raw_row in enumerate(reader, start=2):
            if not raw_row:
                continue
            values_raw = raw_row[1:]
            if all(cell.strip() == "" for cell in values_raw):
                continue
            if len(values_raw) != len(tickers):
                msg = f"Row {row_idx} has {len(values_raw)} columns, expected {len(tickers)}"
                raise ValueError(msg)
            parsed = [float(cell) for cell in values_raw]
            if not all(math.isfinite(val) for val in parsed):
                msg = f"Non-finite return at CSV row {row_idx}"
                raise ValueError(msg)
            dates.append(raw_row[0].strip())
            rows.append(parsed)
    returns = np.asarray(rows, dtype=np.float64)
    return dates, tickers, returns


def compute_empirical_cvar(losses: np.ndarray, alpha: float = DEFAULT_CVAR_ALPHA) -> float:
    n_obs = losses.shape[0]
    tail_mass = (1.0 - alpha) * n_obs
    sorted_desc = np.sort(losses)[::-1]
    whole = math.floor(tail_mass)
    frac = tail_mass - whole
    tail_sum = float(np.sum(sorted_desc[:whole]))
    if frac > 0.0 and whole < n_obs:
        tail_sum += frac * float(sorted_desc[whole])
    return tail_sum / tail_mass


def compute_portfolio_stats(
    returns: np.ndarray,
    weights: np.ndarray,
    alpha: float = DEFAULT_CVAR_ALPHA,
) -> tuple[float, float]:
    port_returns = returns @ weights
    vol_ann = float(np.std(port_returns, ddof=1) * SQRT_TRADING_DAYS)
    cvar_ann = compute_empirical_cvar(-port_returns, alpha=alpha) * SQRT_TRADING_DAYS
    return vol_ann, cvar_ann


def project_capped_simplex(values: np.ndarray, upper: float) -> np.ndarray:
    n_assets = values.shape[0]
    if n_assets * upper < 1.0 - 1e-12:
        msg = f"Infeasible capped simplex: {n_assets} * {upper} < 1.0"
        raise ValueError(msg)
    if abs(n_assets * upper - 1.0) <= 1e-12:
        return np.full(n_assets, 1.0 / n_assets, dtype=np.float64)

    # g(lam) = sum(clip(v - lam, 0, upper)) is piecewise-linear & decreasing with breakpoints
    # at {v_i - upper, v_i}. Binary search brackets the exact linear segment in O(log N) steps.
    breakpoints = np.sort(np.concatenate([values - upper, values]))
    lo = 0
    hi = breakpoints.shape[0] - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if float(np.sum(np.clip(values - breakpoints[mid], 0.0, upper))) > 1.0:
            lo = mid
        else:
            hi = mid

    lam_lo = float(breakpoints[lo])
    lam_hi = float(breakpoints[hi])
    sum_lo = float(np.sum(np.clip(values - lam_lo, 0.0, upper)))
    sum_hi = float(np.sum(np.clip(values - lam_hi, 0.0, upper)))
    if sum_lo == sum_hi:
        lam_star = 0.5 * (lam_lo + lam_hi)
    else:
        lam_star = lam_lo + (lam_hi - lam_lo) * (sum_lo - 1.0) / (sum_lo - sum_hi)

    proj = np.clip(values - lam_star, 0.0, upper)
    total = float(np.sum(proj))
    if total > 0.0 and abs(total - 1.0) > 1e-12:
        proj = proj / total
    return proj


def _ensure_psd(cov: np.ndarray, floor: float = 1e-12) -> np.ndarray:
    sym = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    if float(np.min(eigvals)) < floor:
        eigvals = np.maximum(eigvals, floor)
        sym = (eigvecs * eigvals) @ eigvecs.T
        sym = 0.5 * (sym + sym.T)
    return sym


def jorion_bayes_stein_mean(
    sample_mean: np.ndarray,
    cov_lw: np.ndarray,
    n_obs: int,
) -> np.ndarray:
    n_assets = sample_mean.shape[0]
    ones = np.ones(n_assets, dtype=np.float64)
    cov_psd = _ensure_psd(cov_lw, floor=1e-12)
    inv_ones = np.linalg.solve(cov_psd, ones)
    denom_gmv = float(ones @ inv_ones)
    mu_gmv = float((inv_ones @ sample_mean) / denom_gmv)

    diff = sample_mean - mu_gmv * ones
    inv_diff = np.linalg.solve(cov_psd, diff)
    scale = max(n_obs - n_assets - 2, 1) / max(n_obs - 1, 1)
    quad_form = max(float(n_obs * scale * (diff @ inv_diff)), 0.0)
    shrink_weight = (n_assets + 2.0) / ((n_assets + 2.0) + quad_form)
    shrink_weight = min(max(shrink_weight, 0.0), 1.0)
    return (1.0 - shrink_weight) * sample_mean + shrink_weight * mu_gmv * ones


def _validate_basic_feasibility(
    returns: np.ndarray,
    risk_level: float,
    max_weight: float,
) -> bool:
    if returns.ndim != 2 or returns.shape[0] < 2 or returns.shape[1] < 1:
        return False
    if not (math.isfinite(risk_level) and risk_level > 0.0):
        return False
    if not (math.isfinite(max_weight) and 0.0 < max_weight <= 1.0):
        return False
    n_assets = returns.shape[1]
    return n_assets * max_weight >= 1.0 - 1e-12


def _greedy_max_return_weights(mu: np.ndarray, max_weight: float) -> np.ndarray:
    n_assets = mu.shape[0]
    order = np.argsort(-mu, kind="mergesort")
    weights = np.zeros(n_assets, dtype=np.float64)
    remaining = 1.0
    for idx in order:
        alloc = min(max_weight, remaining)
        weights[idx] = alloc
        remaining -= alloc
        if remaining <= 1e-15:
            break
    return weights


def _solve_capped_qp_fista(
    quad_mat: np.ndarray,
    linear_vec: np.ndarray,
    max_weight: float,
    w_init: np.ndarray | None = None,
    max_iter: int = 1200,
    tol: float = 1e-10,
) -> np.ndarray:
    n_assets = linear_vec.shape[0]
    eig_max = float(np.linalg.eigvalsh(quad_mat)[-1])
    step = 1.0 / max(eig_max, 1e-12)

    x = (
        np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
        if w_init is None
        else w_init.astype(np.float64, copy=True)
    )
    y = x.copy()
    t = 1.0

    for _ in range(max_iter):
        grad = quad_mat @ y - linear_vec
        x_next = project_capped_simplex(y - step * grad, max_weight)
        diff = x_next - x
        if float(np.max(np.abs(diff))) <= tol:
            x = x_next
            break
        # Adaptive gradient restart (O'Donoghue & Candes, 2015)
        if float((y - x_next) @ diff) > 0.0:
            t = 1.0
            y = x_next.copy()
        else:
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            y = x_next + ((t - 1.0) / t_next) * diff
            t = t_next
        x = x_next
    return x


def _solve_mvo_core(
    mu_ann: np.ndarray,
    cov_ann: np.ndarray,
    risk_level: float,
    max_weight: float,
    l2_penalty_ann: float = 0.0,
    compute_min_risk: bool = False,
) -> tuple[np.ndarray | None, float | None, float | None]:
    n_assets = mu_ann.shape[0]
    cov_psd = _ensure_psd(cov_ann, floor=1e-12)
    target_var = risk_level * risk_level

    # 1. Check unconstrained-risk optimum first (fast path when risk ceiling is inactive)
    if l2_penalty_ann > 0.0:
        w_uncon = project_capped_simplex(mu_ann / (2.0 * l2_penalty_ann), max_weight)
    else:
        w_uncon = _greedy_max_return_weights(mu_ann, max_weight)

    vol_uncon = math.sqrt(max(float(w_uncon @ cov_psd @ w_uncon), 0.0))

    min_vol: float | None = None
    w_gmv: np.ndarray | None = None

    def _get_gmv() -> tuple[np.ndarray, float]:
        nonlocal w_gmv, min_vol
        if w_gmv is not None and min_vol is not None:
            return w_gmv, min_vol
        inv_vol = 1.0 / np.sqrt(np.maximum(np.diag(cov_psd), 1e-12))
        w0 = project_capped_simplex(inv_vol / np.sum(inv_vol), max_weight)
        if n_assets <= 40:
            res: OptimizeResult = minimize(
                fun=lambda w: 0.5 * float(w @ cov_psd @ w),
                x0=w0,
                jac=lambda w: cov_psd @ w,
                method="SLSQP",
                bounds=[(0.0, max_weight)] * n_assets,
                constraints=[
                    {
                        "type": "eq",
                        "fun": lambda w: float(np.sum(w) - 1.0),
                        "jac": lambda _w: np.ones(n_assets, dtype=np.float64),
                    }
                ],
                options={"ftol": 1e-12, "maxiter": 300},
            )
            if res.success and np.all(np.isfinite(res.x)):
                w_sol = project_capped_simplex(np.asarray(res.x, dtype=np.float64), max_weight)
            else:
                w_sol = _solve_capped_qp_fista(
                    quad_mat=cov_psd,
                    linear_vec=np.zeros(n_assets, dtype=np.float64),
                    max_weight=max_weight,
                    w_init=w0,
                    max_iter=1000,
                    tol=1e-10,
                )
        else:
            w_sol = _solve_capped_qp_fista(
                quad_mat=cov_psd,
                linear_vec=np.zeros(n_assets, dtype=np.float64),
                max_weight=max_weight,
                w_init=w0,
                max_iter=800,
                tol=1e-9,
            )
        w_gmv = w_sol
        min_vol = math.sqrt(max(float(w_sol @ cov_psd @ w_sol), 0.0))
        return w_gmv, min_vol

    if compute_min_risk:
        _get_gmv()

    if vol_uncon <= risk_level + 1e-10:
        return w_uncon, vol_uncon, min_vol

    w_min, v_min = _get_gmv()
    if v_min > risk_level + FEASIBILITY_TOL:
        return None, None, v_min
    if v_min >= risk_level - 1e-9:
        return w_min, v_min, v_min

    # 2. Risk constraint is strictly active: solve via SLSQP (small N) or Lagrangian bisection
    def _obj(w: np.ndarray) -> float:
        return -float(mu_ann @ w) + l2_penalty_ann * float(w @ w)

    def _jac(w: np.ndarray) -> np.ndarray:
        return -mu_ann + 2.0 * l2_penalty_ann * w

    # Find exact feasible boundary warm start on segment [w_min, w_uncon]
    lo_t, hi_t = 0.0, 1.0
    for _ in range(40):
        mid_t = 0.5 * (lo_t + hi_t)
        w_mid = (1.0 - mid_t) * w_min + mid_t * w_uncon
        if float(w_mid @ cov_psd @ w_mid) <= target_var:
            lo_t = mid_t
        else:
            hi_t = mid_t
    w_start = (1.0 - lo_t) * w_min + lo_t * w_uncon

    best_w: np.ndarray | None = None
    best_obj = float("inf")

    if n_assets <= 35:
        res = minimize(
            fun=_obj,
            x0=w_start,
            jac=_jac,
            method="SLSQP",
            bounds=[(0.0, max_weight)] * n_assets,
            constraints=[
                {
                    "type": "eq",
                    "fun": lambda w: float(np.sum(w) - 1.0),
                    "jac": lambda _w: np.ones(n_assets, dtype=np.float64),
                },
                {
                    "type": "ineq",
                    "fun": lambda w: target_var - float(w @ cov_psd @ w),
                    "jac": lambda w: -2.0 * (cov_psd @ w),
                },
            ],
            options={"ftol": 1e-12, "maxiter": 400},
        )
        if res.success and np.all(np.isfinite(res.x)):
            cand = project_capped_simplex(np.asarray(res.x, dtype=np.float64), max_weight)
            cand_vol = math.sqrt(max(float(cand @ cov_psd @ cand), 0.0))
            if cand_vol <= risk_level + FEASIBILITY_TOL:
                best_w = cand
                best_obj = _obj(cand)

    # Lagrangian dual bisection (primary for N > 35, fallback if SLSQP missed tolerance)
    if best_w is None:
        eye_mat = np.eye(n_assets, dtype=np.float64)
        reg_diag = 2.0 * l2_penalty_ann * eye_mat

        def _solve_for_gamma(gamma: float, w_warm: np.ndarray, tol: float = 1e-8) -> np.ndarray:
            q_mat = gamma * cov_psd + reg_diag
            return _solve_capped_qp_fista(
                quad_mat=q_mat,
                linear_vec=mu_ann,
                max_weight=max_weight,
                w_init=w_warm,
                max_iter=350,
                tol=tol,
            )

        gamma_lo = 1e-4
        gamma_hi = 1.0
        w_warm = w_start.copy()
        # Expand upper bracket until vol <= risk_level
        for _ in range(30):
            w_hi = _solve_for_gamma(gamma_hi, w_warm)
            vol_hi = math.sqrt(max(float(w_hi @ cov_psd @ w_hi), 0.0))
            if vol_hi <= risk_level:
                break
            gamma_lo = gamma_hi
            gamma_hi *= 4.0
            w_warm = w_hi
        else:
            w_hi = w_min

        # Shrink lower bracket if needed
        w_lo = _solve_for_gamma(gamma_lo, w_uncon)
        if math.sqrt(max(float(w_lo @ cov_psd @ w_lo), 0.0)) < risk_level:
            for _ in range(20):
                gamma_lo *= 0.25
                w_lo = _solve_for_gamma(gamma_lo, w_uncon)
                if math.sqrt(max(float(w_lo @ cov_psd @ w_lo), 0.0)) >= risk_level:
                    break

        w_feasible = w_hi
        for _ in range(28):
            gamma_mid = math.sqrt(gamma_lo * gamma_hi)
            w_mid = _solve_for_gamma(gamma_mid, w_feasible)
            vol_mid = math.sqrt(max(float(w_mid @ cov_psd @ w_mid), 0.0))
            if vol_mid <= risk_level:
                w_feasible = w_mid
                gamma_hi = gamma_mid
            else:
                gamma_lo = gamma_mid
            if abs(vol_mid - risk_level) <= 1e-6:
                if vol_mid <= risk_level + FEASIBILITY_TOL:
                    w_feasible = w_mid
                break

        cand_vol = math.sqrt(max(float(w_feasible @ cov_psd @ w_feasible), 0.0))
        if cand_vol <= risk_level + FEASIBILITY_TOL and _obj(w_feasible) < best_obj:
            best_w = w_feasible

    if best_w is None:
        return w_min, v_min, v_min

    ex_ante_vol = math.sqrt(max(float(best_w @ cov_psd @ best_w), 0.0))
    return best_w, ex_ante_vol, min_vol


def _solve_cvar_lp(
    returns: np.ndarray,
    mu_daily: np.ndarray,
    risk_level: float,
    max_weight: float,
    epsilon: float = 0.0,
    alpha: float = DEFAULT_CVAR_ALPHA,
    compute_min_risk: bool = False,
) -> tuple[np.ndarray | None, float | None, float | None]:
    n_obs, n_assets = returns.shape
    daily_limit = risk_level / SQRT_TRADING_DAYS
    inv_tail = 1.0 / ((1.0 - alpha) * n_obs)
    use_dro = epsilon > 0.0

    # Construct sparse constraint matrices once for both main LP and optional min-CVaR LP
    neg_r_csc = sparse.csc_matrix(-returns)
    neg_ones_t = sparse.csc_matrix(-np.ones((n_obs, 1), dtype=np.float64))
    neg_eye_t = -sparse.eye(n_obs, format="csc", dtype=np.float64)
    tail_row_u = sparse.csc_matrix(np.full((1, n_obs), inv_tail, dtype=np.float64))

    if use_dro:
        # x = [w (N), m (1), tau (1), u (T)]
        n_vars = n_assets + 2 + n_obs
        zero_t1 = sparse.csc_matrix((n_obs, 1), dtype=np.float64)
        # Scenario constraints: -R w - tau - u <= 0
        a_scen = sparse.hstack([neg_r_csc, zero_t1, neg_ones_t, neg_eye_t], format="csc")
        # Infinity-norm constraints: w_i - m <= 0
        a_inf = sparse.hstack(
            [
                sparse.eye(n_assets, format="csc", dtype=np.float64),
                sparse.csc_matrix(-np.ones((n_assets, 1), dtype=np.float64)),
                sparse.csc_matrix((n_assets, 1 + n_obs), dtype=np.float64),
            ],
            format="csc",
        )
        # Worst-case CVaR constraint: (eps/(1-alpha))*m + tau + inv_tail * sum(u) <= daily_limit
        a_cvar = sparse.hstack(
            [
                sparse.csc_matrix((1, n_assets), dtype=np.float64),
                sparse.csc_matrix([[epsilon / (1.0 - alpha)]], dtype=np.float64),
                sparse.csc_matrix([[1.0]], dtype=np.float64),
                tail_row_u,
            ],
            format="csc",
        )
        a_ub = sparse.vstack([a_scen, a_inf, a_cvar], format="csc")
        b_ub = np.zeros(n_obs + n_assets + 1, dtype=np.float64)
        b_ub[-1] = daily_limit

        a_eq = sparse.hstack(
            [
                sparse.csc_matrix(np.ones((1, n_assets), dtype=np.float64)),
                sparse.csc_matrix((1, 2 + n_obs), dtype=np.float64),
            ],
            format="csc",
        )
        b_eq = np.array([1.0], dtype=np.float64)

        c_main = np.zeros(n_vars, dtype=np.float64)
        c_main[:n_assets] = -mu_daily
        c_main[n_assets] = epsilon

        bounds: list[tuple[float | None, float | None]] = (
            [(0.0, max_weight)] * n_assets
            + [(0.0, max_weight)]
            + [(None, None)]
            + [(0.0, None)] * n_obs
        )
    else:
        # x = [w (N), tau (1), u (T)]
        n_vars = n_assets + 1 + n_obs
        a_scen = sparse.hstack([neg_r_csc, neg_ones_t, neg_eye_t], format="csc")
        a_cvar = sparse.hstack(
            [
                sparse.csc_matrix((1, n_assets), dtype=np.float64),
                sparse.csc_matrix([[1.0]], dtype=np.float64),
                tail_row_u,
            ],
            format="csc",
        )
        a_ub = sparse.vstack([a_scen, a_cvar], format="csc")
        b_ub = np.zeros(n_obs + 1, dtype=np.float64)
        b_ub[-1] = daily_limit

        a_eq = sparse.hstack(
            [
                sparse.csc_matrix(np.ones((1, n_assets), dtype=np.float64)),
                sparse.csc_matrix((1, 1 + n_obs), dtype=np.float64),
            ],
            format="csc",
        )
        b_eq = np.array([1.0], dtype=np.float64)

        c_main = np.zeros(n_vars, dtype=np.float64)
        c_main[:n_assets] = -mu_daily

        bounds = [(0.0, max_weight)] * n_assets + [(None, None)] + [(0.0, None)] * n_obs

    def _solve_min_cvar() -> float | None:
        a_ub_min = a_ub[:-1, :]
        b_ub_min = b_ub[:-1]
        c_min = np.zeros(n_vars, dtype=np.float64)
        if use_dro:
            c_min[n_assets] = epsilon / (1.0 - alpha)
            c_min[n_assets + 1] = 1.0
            c_min[n_assets + 2 :] = inv_tail
        else:
            c_min[n_assets] = 1.0
            c_min[n_assets + 1 :] = inv_tail
        res_min = linprog(
            c=c_min,
            A_ub=a_ub_min,
            b_ub=b_ub_min,
            A_eq=a_eq,
            b_eq=b_eq,
            bounds=bounds,
            method="highs",
        )
        if not res_min.success or res_min.fun is None:
            return None
        return float(res_min.fun * SQRT_TRADING_DAYS)

    res = linprog(
        c=c_main,
        A_ub=a_ub,
        b_ub=b_ub,
        A_eq=a_eq,
        b_eq=b_eq,
        bounds=bounds,
        method="highs",
    )

    if not res.success or res.x is None:
        min_risk = _solve_min_cvar()
        return None, None, min_risk

    weights = np.clip(np.asarray(res.x[:n_assets], dtype=np.float64), 0.0, max_weight)
    weights_sum = float(np.sum(weights))
    if weights_sum <= 0.0 or not np.all(np.isfinite(weights)):
        return None, None, _solve_min_cvar()
    if abs(weights_sum - 1.0) > 1e-12:
        weights = project_capped_simplex(weights, max_weight)

    emp_cvar_daily = compute_empirical_cvar(-(returns @ weights), alpha=alpha)
    wc_cvar_daily = emp_cvar_daily + (epsilon / (1.0 - alpha)) * float(np.max(weights))
    ex_ante_ann = wc_cvar_daily * SQRT_TRADING_DAYS

    if ex_ante_ann > risk_level + FEASIBILITY_TOL:
        return None, None, _solve_min_cvar()

    min_risk = _solve_min_cvar() if compute_min_risk else None
    return weights, ex_ante_ann, min_risk


def solve_equal_weight(
    returns: np.ndarray,
    risk_level: float,
    max_weight: float,
) -> ModelOutput:
    t0 = time.perf_counter()
    if not _validate_basic_feasibility(returns, risk_level, max_weight):
        elapsed = (time.perf_counter() - t0) * 1000.0
        return ModelOutput("equal_weight", None, "infeasible", elapsed, None, None, None)

    n_assets = returns.shape[1]
    weights = np.full(n_assets, 1.0 / n_assets, dtype=np.float64)
    vol_ann, cvar_ann = compute_portfolio_stats(returns, weights)
    elapsed = (time.perf_counter() - t0) * 1000.0
    return ModelOutput(
        model_name="equal_weight",
        weights=weights,
        status="optimal",
        solve_ms=elapsed,
        in_sample_vol_ann=vol_ann,
        in_sample_cvar95_ann=cvar_ann,
        min_achievable_risk=vol_ann,
        ex_ante_risk=vol_ann,
        risk_metric="vol_ann",
        exceeds_risk_level=vol_ann > risk_level + FEASIBILITY_TOL,
    )


def solve_markowitz_classic(
    returns: np.ndarray,
    risk_level: float,
    max_weight: float,
    compute_min_risk: bool = False,
) -> ModelOutput:
    t0 = time.perf_counter()
    if not _validate_basic_feasibility(returns, risk_level, max_weight):
        elapsed = (time.perf_counter() - t0) * 1000.0
        return ModelOutput("markowitz_classic", None, "infeasible", elapsed, None, None, None)

    mu_ann = np.mean(returns, axis=0) * TRADING_DAYS_PER_YEAR
    cov_ann = np.cov(returns, rowvar=False, ddof=1) * TRADING_DAYS_PER_YEAR
    cov_ann = np.atleast_2d(cov_ann)

    weights, ex_ante_vol, min_vol = _solve_mvo_core(
        mu_ann=mu_ann,
        cov_ann=cov_ann,
        risk_level=risk_level,
        max_weight=max_weight,
        l2_penalty_ann=0.0,
        compute_min_risk=compute_min_risk,
    )
    elapsed = (time.perf_counter() - t0) * 1000.0

    if weights is None:
        return ModelOutput(
            model_name="markowitz_classic",
            weights=None,
            status="infeasible",
            solve_ms=elapsed,
            in_sample_vol_ann=None,
            in_sample_cvar95_ann=None,
            min_achievable_risk=min_vol,
            ex_ante_risk=None,
            risk_metric="vol_ann",
            exceeds_risk_level=False,
        )

    vol_ann, cvar_ann = compute_portfolio_stats(returns, weights)
    return ModelOutput(
        model_name="markowitz_classic",
        weights=weights,
        status="optimal",
        solve_ms=elapsed,
        in_sample_vol_ann=vol_ann,
        in_sample_cvar95_ann=cvar_ann,
        min_achievable_risk=min_vol,
        ex_ante_risk=ex_ante_vol,
        risk_metric="vol_ann",
        exceeds_risk_level=bool(
            ex_ante_vol is not None and ex_ante_vol > risk_level + FEASIBILITY_TOL
        ),
    )


def solve_shrunk_mvo_l2(
    returns: np.ndarray,
    risk_level: float,
    max_weight: float,
    l2_penalty_ann: float = DEFAULT_L2_PENALTY_ANN,
    compute_min_risk: bool = False,
) -> ModelOutput:
    t0 = time.perf_counter()
    if not _validate_basic_feasibility(returns, risk_level, max_weight):
        elapsed = (time.perf_counter() - t0) * 1000.0
        return ModelOutput("shrunk_mvo_l2", None, "infeasible", elapsed, None, None, None)

    n_obs = returns.shape[0]
    lw = LedoitWolf(assume_centered=False).fit(returns)
    cov_lw_daily = np.asarray(lw.covariance_, dtype=np.float64)
    mu_sample_daily = np.mean(returns, axis=0)
    mu_bs_daily = jorion_bayes_stein_mean(mu_sample_daily, cov_lw_daily, n_obs)

    mu_ann = mu_bs_daily * TRADING_DAYS_PER_YEAR
    cov_ann = cov_lw_daily * TRADING_DAYS_PER_YEAR

    weights, ex_ante_vol, min_vol = _solve_mvo_core(
        mu_ann=mu_ann,
        cov_ann=cov_ann,
        risk_level=risk_level,
        max_weight=max_weight,
        l2_penalty_ann=l2_penalty_ann,
        compute_min_risk=compute_min_risk,
    )
    elapsed = (time.perf_counter() - t0) * 1000.0

    if weights is None:
        return ModelOutput(
            model_name="shrunk_mvo_l2",
            weights=None,
            status="infeasible",
            solve_ms=elapsed,
            in_sample_vol_ann=None,
            in_sample_cvar95_ann=None,
            min_achievable_risk=min_vol,
            ex_ante_risk=None,
            risk_metric="vol_ann",
            exceeds_risk_level=False,
        )

    vol_ann, cvar_ann = compute_portfolio_stats(returns, weights)
    return ModelOutput(
        model_name="shrunk_mvo_l2",
        weights=weights,
        status="optimal",
        solve_ms=elapsed,
        in_sample_vol_ann=vol_ann,
        in_sample_cvar95_ann=cvar_ann,
        min_achievable_risk=min_vol,
        ex_ante_risk=ex_ante_vol,
        risk_metric="vol_ann",
        exceeds_risk_level=bool(
            ex_ante_vol is not None and ex_ante_vol > risk_level + FEASIBILITY_TOL
        ),
    )


def solve_cvar_standard(
    returns: np.ndarray,
    risk_level: float,
    max_weight: float,
    alpha: float = DEFAULT_CVAR_ALPHA,
    compute_min_risk: bool = False,
) -> ModelOutput:
    t0 = time.perf_counter()
    if not _validate_basic_feasibility(returns, risk_level, max_weight):
        elapsed = (time.perf_counter() - t0) * 1000.0
        return ModelOutput(
            "cvar_standard",
            None,
            "infeasible",
            elapsed,
            None,
            None,
            None,
            risk_metric="cvar95_ann",
        )

    mu_daily = np.mean(returns, axis=0)
    weights, ex_ante_cvar, min_cvar = _solve_cvar_lp(
        returns=returns,
        mu_daily=mu_daily,
        risk_level=risk_level,
        max_weight=max_weight,
        epsilon=0.0,
        alpha=alpha,
        compute_min_risk=compute_min_risk,
    )
    elapsed = (time.perf_counter() - t0) * 1000.0

    if weights is None:
        return ModelOutput(
            model_name="cvar_standard",
            weights=None,
            status="infeasible",
            solve_ms=elapsed,
            in_sample_vol_ann=None,
            in_sample_cvar95_ann=None,
            min_achievable_risk=min_cvar,
            ex_ante_risk=None,
            risk_metric="cvar95_ann",
            exceeds_risk_level=False,
        )

    vol_ann, cvar_ann = compute_portfolio_stats(returns, weights, alpha=alpha)
    return ModelOutput(
        model_name="cvar_standard",
        weights=weights,
        status="optimal",
        solve_ms=elapsed,
        in_sample_vol_ann=vol_ann,
        in_sample_cvar95_ann=cvar_ann,
        min_achievable_risk=min_cvar,
        ex_ante_risk=ex_ante_cvar,
        risk_metric="cvar95_ann",
        exceeds_risk_level=bool(
            ex_ante_cvar is not None and ex_ante_cvar > risk_level + FEASIBILITY_TOL
        ),
    )


def solve_dro_cvar_wasserstein(
    returns: np.ndarray,
    risk_level: float,
    max_weight: float,
    epsilon_multiplier: float = DEFAULT_EPSILON_MULTIPLIER,
    alpha: float = DEFAULT_CVAR_ALPHA,
    use_bayes_stein_mean: bool = False,
    compute_min_risk: bool = False,
) -> ModelOutput:
    model_name = "dro_cvar_bayes_stein" if use_bayes_stein_mean else "dro_cvar_wasserstein"
    t0 = time.perf_counter()
    if not _validate_basic_feasibility(returns, risk_level, max_weight):
        elapsed = (time.perf_counter() - t0) * 1000.0
        return ModelOutput(
            model_name,
            None,
            "infeasible",
            elapsed,
            None,
            None,
            None,
            risk_metric="worst_case_cvar95_ann",
        )

    daily_vols = np.std(returns, axis=0, ddof=1)
    median_daily_vol = float(np.median(daily_vols))
    epsilon = max(epsilon_multiplier * median_daily_vol, 0.0)

    if use_bayes_stein_mean:
        lw = LedoitWolf(assume_centered=False).fit(returns)
        cov_lw_daily = np.asarray(lw.covariance_, dtype=np.float64)
        mu_daily = jorion_bayes_stein_mean(np.mean(returns, axis=0), cov_lw_daily, returns.shape[0])
    else:
        mu_daily = np.mean(returns, axis=0)

    weights, ex_ante_wc_cvar, min_wc_cvar = _solve_cvar_lp(
        returns=returns,
        mu_daily=mu_daily,
        risk_level=risk_level,
        max_weight=max_weight,
        epsilon=epsilon,
        alpha=alpha,
        compute_min_risk=compute_min_risk,
    )
    elapsed = (time.perf_counter() - t0) * 1000.0

    if weights is None:
        return ModelOutput(
            model_name=model_name,
            weights=None,
            status="infeasible",
            solve_ms=elapsed,
            in_sample_vol_ann=None,
            in_sample_cvar95_ann=None,
            min_achievable_risk=min_wc_cvar,
            ex_ante_risk=None,
            risk_metric="worst_case_cvar95_ann",
            exceeds_risk_level=False,
        )

    vol_ann, cvar_ann = compute_portfolio_stats(returns, weights, alpha=alpha)
    return ModelOutput(
        model_name=model_name,
        weights=weights,
        status="optimal",
        solve_ms=elapsed,
        in_sample_vol_ann=vol_ann,
        in_sample_cvar95_ann=cvar_ann,
        min_achievable_risk=min_wc_cvar,
        ex_ante_risk=ex_ante_wc_cvar,
        risk_metric="worst_case_cvar95_ann",
        exceeds_risk_level=bool(
            ex_ante_wc_cvar is not None and ex_ante_wc_cvar > risk_level + FEASIBILITY_TOL
        ),
    )


def _cluster_inverse_cvar_risk(
    returns: np.ndarray,
    indices: list[int],
    asset_cvars: np.ndarray,
    alpha: float,
) -> float:
    if len(indices) == 1:
        return float(max(asset_cvars[indices[0]], 1e-8))
    inv_risk = 1.0 / np.maximum(asset_cvars[indices], 1e-8)
    local_w = inv_risk / float(np.sum(inv_risk))
    cluster_losses = -(returns[:, indices] @ local_w)
    return max(compute_empirical_cvar(cluster_losses, alpha=alpha), 1e-8)


def solve_herc_cvar(
    returns: np.ndarray,
    risk_level: float,
    max_weight: float,
    alpha: float = DEFAULT_CVAR_ALPHA,
) -> ModelOutput:
    t0 = time.perf_counter()
    if not _validate_basic_feasibility(returns, risk_level, max_weight):
        elapsed = (time.perf_counter() - t0) * 1000.0
        return ModelOutput(
            "herc_cvar",
            None,
            "infeasible",
            elapsed,
            None,
            None,
            None,
            risk_metric="cvar95_ann",
        )

    n_assets = returns.shape[1]
    if n_assets == 1:
        raw_weights = np.array([1.0], dtype=np.float64)
    else:
        stds = np.std(returns, axis=0, ddof=1)
        safe_stds = np.where(stds > 1e-12, stds, 1.0)
        centered = returns - np.mean(returns, axis=0, keepdims=True)
        normed = centered / safe_stds
        corr = (normed.T @ normed) / max(returns.shape[0] - 1, 1)
        corr = np.clip(0.5 * (corr + corr.T), -1.0, 1.0)
        np.fill_diagonal(corr, 1.0)
        # Zero-variance assets have zero correlation with others
        zero_mask = stds <= 1e-12
        if np.any(zero_mask):
            corr[zero_mask, :] = 0.0
            corr[:, zero_mask] = 0.0
            np.fill_diagonal(corr, 1.0)

        dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
        np.fill_diagonal(dist, 0.0)
        condensed = squareform(dist, checks=False)
        z_mat = linkage(condensed, method="ward")
        root = to_tree(z_mat, rd=False)
        assert isinstance(root, ClusterNode)

        asset_cvars = np.array(
            [
                max(compute_empirical_cvar(-returns[:, idx], alpha=alpha), 1e-8)
                for idx in range(n_assets)
            ],
            dtype=np.float64,
        )

        raw_weights = np.ones(n_assets, dtype=np.float64)

        def _recurse(node: ClusterNode, alloc: float) -> None:
            if node.is_leaf():
                raw_weights[node.id] = alloc
                return
            left = node.get_left()
            right = node.get_right()
            assert left is not None and right is not None
            left_ids = left.pre_order()
            right_ids = right.pre_order()
            rc_left = _cluster_inverse_cvar_risk(returns, left_ids, asset_cvars, alpha)
            rc_right = _cluster_inverse_cvar_risk(returns, right_ids, asset_cvars, alpha)
            left_share = rc_right / (rc_left + rc_right)
            _recurse(left, alloc * left_share)
            _recurse(right, alloc * (1.0 - left_share))

        _recurse(root, 1.0)

    weights = project_capped_simplex(raw_weights, max_weight)
    vol_ann, cvar_ann = compute_portfolio_stats(returns, weights, alpha=alpha)
    elapsed = (time.perf_counter() - t0) * 1000.0
    return ModelOutput(
        model_name="herc_cvar",
        weights=weights,
        status="optimal",
        solve_ms=elapsed,
        in_sample_vol_ann=vol_ann,
        in_sample_cvar95_ann=cvar_ann,
        min_achievable_risk=cvar_ann,
        ex_ante_risk=cvar_ann,
        risk_metric="cvar95_ann",
        exceeds_risk_level=cvar_ann > risk_level + FEASIBILITY_TOL,
    )
