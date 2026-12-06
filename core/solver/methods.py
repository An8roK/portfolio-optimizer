"""Pluggable SOLVER_REGISTRY implementing 6 discrete institutional portfolio solvers."""

from __future__ import annotations

import time
from typing import Callable

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from core.engine.contracts import DEFAULT_LIQUID_TICKERS, ConstraintSpec
from core.engine.optimizer import (
    TRADING_DAYS,
    _project_bounded_simplex_arrays,
    ledoit_wolf_covariance,
)
from core.solver.contracts import (
    SOLVER_DISPLAY_NAMES,
    BlackLittermanDiagnostics,
    ConstraintEnforcementNote,
    OptimizationRequest,
    SolverMethod,
    SolverResult,
)
from core.solver.views import (
    DEFAULT_TAU,
    build_policy_prior_weights,
    compute_black_litterman_posterior,
    compute_reverse_mvo_prior,
    infer_risk_aversion_delta,
    translate_signals_to_views,
)

SolverCallable = Callable[[OptimizationRequest], SolverResult]


def _estimate_stats(request: OptimizationRequest) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame]:
    """Compute annualized mean returns, Ledoit-Wolf (or sample) covariance, and correlation."""
    clean = request.returns_df[request.tickers].dropna(how="any")
    if len(clean) < 2:
        raise ValueError("At least 2 overlapping return observations are required to optimize.")
    mean_ann = clean.mean() * TRADING_DAYS
    if request.spec.use_ledoit_wolf:
        cov_ann, _ = ledoit_wolf_covariance(clean)
    else:
        cov_ann = clean.cov() * TRADING_DAYS
    corr_np = clean.corr().fillna(0.0).to_numpy(dtype=float, copy=True)
    np.fill_diagonal(corr_np, 1.0)
    corr = pd.DataFrame(corr_np, index=clean.columns, columns=clean.columns)
    return mean_ann, cov_ann, corr


def _psd_sqrt_factor(cov_np: np.ndarray) -> np.ndarray:
    """Return matrix F such that F @ F.T == Sigma_psd for exact convex SOCP volatility constraints."""
    sym = 0.5 * (cov_np + cov_np.T)
    eigvals, eigvecs = np.linalg.eigh(sym)
    eigvals_pos = np.maximum(eigvals, 1e-12)
    return eigvecs * np.sqrt(eigvals_pos)


def _solve_cvxpy(prob: cp.Problem) -> tuple[str, bool]:
    """Solve a convex CVXPY problem with CLARABEL primary and SCS fallback."""
    for solver_name, kwargs in (
        (cp.CLARABEL, {"tol_gap_abs": 1e-8, "tol_gap_rel": 1e-8, "tol_feas": 1e-8}),
        (cp.SCS, {"eps": 1e-6, "max_iters": 4000}),
    ):
        try:
            prob.solve(solver=solver_name, **kwargs)
            if prob.status in {cp.OPTIMAL, cp.OPTIMAL_INACCURATE}:
                return str(prob.status).upper(), True
        except Exception:
            continue
    return str(prob.status or "SOLVER_ERROR").upper(), False


def _asset_group_indices(
    tickers: list[str],
    request: OptimizationRequest,
) -> tuple[list[int], list[int]]:
    """Return (liquid_indices, satellite_indices) aligned to tickers."""
    excluded = set(request.spec.excluded_tickers)
    liq_set = set(request.spec.liquid_tickers) | set(DEFAULT_LIQUID_TICKERS)
    liq_idx: list[int] = []
    sat_idx: list[int] = []
    for i, t in enumerate(tickers):
        if t in excluded:
            continue
        meta = request.asset_metadata.get(t, {})
        ac = str(meta.get("ips_asset_class", ""))
        is_liq = bool(meta.get("is_liquid")) or (t in liq_set) or ac in {"Cash", "Sovereign Bonds"}
        is_sat = (
            bool(meta.get("is_satellite"))
            if meta.get("is_satellite") is not None
            else str(meta.get("asset_type", "")).upper() == "EQUITY"
        )
        if is_liq:
            liq_idx.append(i)
        if is_sat:
            sat_idx.append(i)
    return liq_idx, sat_idx


def _build_convex_constraints(
    w: cp.Variable,
    tickers: list[str],
    cov_np: np.ndarray,
    request: OptimizationRequest,
    prior_weights: dict[str, float] | None = None,
    enforce_taa_corridor: bool = False,
    enforce_vol_cap: bool = True,
) -> tuple[list[cp.Constraint], np.ndarray, np.ndarray, list[ConstraintEnforcementNote]]:
    """Assemble shared convex IPS constraints and baseline enforcement notes."""
    spec = request.spec
    lows, highs = spec.resolve_bounds(tickers)
    constraints: list[cp.Constraint] = [
        cp.sum(w) == 1.0,
        w >= lows,
        w <= highs,
    ]
    notes: list[ConstraintEnforcementNote] = [
        ConstraintEnforcementNote(
            constraint_name="Simplex & Position Bounds",
            status="ENFORCED",
            detail=f"Long-only sum=100%, default bounds [{spec.default_min_weight:.0%}, {spec.default_max_weight:.0%}]",
        )
    ]

    liq_idx, sat_idx = _asset_group_indices(tickers, request)

    # Liquidity sleeve floor
    if spec.min_liquidity_pct > 1e-9:
        if liq_idx:
            max_liq_cap = float(highs[liq_idx].sum())
            if max_liq_cap >= spec.min_liquidity_pct - 1e-9:
                constraints.append(cp.sum(w[liq_idx]) >= spec.min_liquidity_pct)
                notes.append(
                    ConstraintEnforcementNote(
                        constraint_name="Liquidity Sleeve Floor",
                        status="ENFORCED",
                        detail=f"Liquid sleeve >= {spec.min_liquidity_pct:.1%} across {len(liq_idx)} asset(s)",
                    )
                )
            else:
                notes.append(
                    ConstraintEnforcementNote(
                        constraint_name="Liquidity Sleeve Floor",
                        status="RELAXED_INFEASIBLE",
                        detail=(
                            f"Required {spec.min_liquidity_pct:.1%} exceeds max liquid capacity "
                            f"{max_liq_cap:.1%} under per-asset caps."
                        ),
                    )
                )
        else:
            notes.append(
                ConstraintEnforcementNote(
                    constraint_name="Liquidity Sleeve Floor",
                    status="POST_CHECK_FLAG",
                    detail=f"IPS requests {spec.min_liquidity_pct:.1%} liquidity floor, but no liquid ETFs in basket.",
                )
            )

    # Satellite sleeve cap
    sat_cap_frac = max(spec.satellite_sleeve_cap_pct / 100.0, 0.0)
    if sat_idx:
        non_sat_cap = float(sum(highs[i] for i in range(len(tickers)) if i not in set(sat_idx)))
        if non_sat_cap >= 1.0 - sat_cap_frac - 1e-9:
            constraints.append(cp.sum(w[sat_idx]) <= sat_cap_frac)
            notes.append(
                ConstraintEnforcementNote(
                    constraint_name="Satellite Sleeve Cap",
                    status="ENFORCED",
                    detail=f"Single-stock satellites <= {sat_cap_frac:.1%} across {len(sat_idx)} holding(s)",
                )
            )
        else:
            notes.append(
                ConstraintEnforcementNote(
                    constraint_name="Satellite Sleeve Cap",
                    status="RELAXED_INFEASIBLE",
                    detail=(
                        f"Satellite cap {sat_cap_frac:.1%} relaxed because non-satellite capacity "
                        f"({non_sat_cap:.1%}) cannot absorb remaining weight."
                    ),
                )
            )

    # TAA departure corridor (used on BL-MVO relative to Policy Prior SAA)
    if enforce_taa_corridor and prior_weights is not None and spec.taa_tilt_budget_pct > 0.0:
        taa_frac = spec.taa_tilt_budget_pct / 100.0
        w_prior = np.array([float(prior_weights.get(t, 0.0)) for t in tickers], dtype=float)
        constraints.append(cp.norm_inf(w - w_prior) <= taa_frac)
        notes.append(
            ConstraintEnforcementNote(
                constraint_name="TAA Tilt Corridor",
                status="ENFORCED",
                detail=f"Max per-asset active tilt ||w - w_prior||_inf <= +/-{taa_frac:.1%}",
            )
        )

    # Exact convex SOCP volatility ceiling: ||F^T w||_2 <= max_volatility
    if enforce_vol_cap and spec.max_volatility is not None:
        factor = _psd_sqrt_factor(cov_np)
        constraints.append(cp.norm2(factor.T @ w) <= float(spec.max_volatility))
        notes.append(
            ConstraintEnforcementNote(
                constraint_name="Volatility Ceiling (SOCP)",
                status="ENFORCED",
                detail=f"Annualized volatility <= {spec.max_volatility:.2%} (exact convex SOCP)",
            )
        )

    return constraints, lows, highs, notes


def _finalize_result(
    *,
    method: SolverMethod,
    tickers: list[str],
    weights_np: np.ndarray,
    eval_mu: pd.Series,
    cov_ann: pd.DataFrame,
    request: OptimizationRequest,
    notes: list[ConstraintEnforcementNote],
    bl_diagnostics: BlackLittermanDiagnostics | None,
    solver_status: str,
    start_time: float,
) -> SolverResult:
    """Compute standardized risk, diversification, turnover, friction, and binding constraint metrics."""
    w = np.clip(np.asarray(weights_np, dtype=float), 0.0, 1.0)
    w_sum = float(w.sum())
    if w_sum > 1e-12:
        w = w / w_sum

    mu_vec = eval_mu.reindex(tickers).fillna(0.0).to_numpy(dtype=float)
    sigma = cov_ann.reindex(index=tickers, columns=tickers).to_numpy(dtype=float)

    exp_ret = float(w @ mu_vec)
    port_var = max(float(w @ sigma @ w), 0.0)
    ann_vol = float(np.sqrt(port_var))
    sharpe = float((exp_ret - request.risk_free_rate) / ann_vol) if ann_vol > 1e-12 else 0.0

    hhi = float(np.sum(w**2))
    effective_n = float(1.0 / hhi) if hhi > 1e-12 else 0.0
    max_w = float(np.max(w)) if len(w) > 0 else 0.0

    # Marginal and percentage risk contributions: RC_i = w_i * (Sigma w)_i / (w^T Sigma w)
    if port_var > 1e-14:
        mrc = sigma @ w
        rc = (w * mrc) / port_var
    else:
        rc = np.zeros_like(w)

    # Turnover & friction relative to current_weights (or policy_prior_weights if no current snapshot)
    ref_map = request.current_weights or request.policy_prior_weights
    if ref_map is not None:
        w_ref = np.array([float(ref_map.get(t, 0.0)) for t in tickers], dtype=float)
        ref_sum = float(w_ref.sum())
        if ref_sum > 1e-12:
            w_ref = w_ref / ref_sum
        turnover_one_way = float(0.5 * np.sum(np.abs(w - w_ref)))
    else:
        turnover_one_way = 0.0

    # Two-way traded notional = 2 * one-way turnover; friction in portfolio bps.
    est_friction_bps = float(2.0 * turnover_one_way * request.spec.est_slippage_bps)

    # Upgrade ENFORCED notes to BINDING where active within tight tolerance.
    final_notes: list[ConstraintEnforcementNote] = []
    for note in notes:
        if (
            note.constraint_name == "Volatility Ceiling (SOCP)"
            and note.status == "ENFORCED"
            and request.spec.max_volatility is not None
            and abs(ann_vol - request.spec.max_volatility) <= 2e-3
        ):
            final_notes.append(
                ConstraintEnforcementNote(
                    constraint_name=note.constraint_name,
                    status="BINDING",
                    detail=f"Binding at {ann_vol:.2%} (cap {request.spec.max_volatility:.2%})",
                )
            )
        else:
            final_notes.append(note)

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    return SolverResult(
        method=method,
        display_name=SOLVER_DISPLAY_NAMES[method],
        weights={t: round(float(val), 6) for t, val in zip(tickers, w)},
        expected_return=exp_ret,
        annualized_vol=ann_vol,
        sharpe_ratio=sharpe,
        effective_n=effective_n,
        hhi=hhi,
        max_weight=max_w,
        turnover_one_way=turnover_one_way,
        est_friction_bps=round(est_friction_bps, 2),
        risk_contributions={t: round(float(val), 6) for t, val in zip(tickers, rc)},
        constraint_notes=final_notes,
        bl_diagnostics=bl_diagnostics,
        solver_status=solver_status,
        solve_time_ms=round(elapsed_ms, 2),
    )


def _solve_mvo_utility(
    request: OptimizationRequest,
    method: SolverMethod,
    mu_series: pd.Series,
    cov_ann: pd.DataFrame,
    prior_weights: dict[str, float] | None,
    bl_diagnostics: BlackLittermanDiagnostics | None,
    enforce_taa_corridor: bool,
    start_time: float,
) -> SolverResult:
    """Shared convex MVO utility solver with graceful TAA/vol-cap feasibility fallback."""
    tickers = request.tickers
    n = len(tickers)
    mu_vec = mu_series.reindex(tickers).fillna(0.0).to_numpy(dtype=float)
    cov_np = cov_ann.reindex(index=tickers, columns=tickers).to_numpy(dtype=float)
    cov_np = 0.5 * (cov_np + cov_np.T)
    delta = request.risk_aversion_delta or infer_risk_aversion_delta(request.spec)
    slippage_frac = float(request.spec.est_slippage_bps) / 10_000.0

    def _attempt(use_taa: bool, use_vol: bool) -> tuple[np.ndarray | None, str, list[ConstraintEnforcementNote]]:
        w = cp.Variable(n)
        constraints, lows, highs, notes = _build_convex_constraints(
            w=w,
            tickers=tickers,
            cov_np=cov_np,
            request=request,
            prior_weights=prior_weights,
            enforce_taa_corridor=use_taa,
            enforce_vol_cap=use_vol,
        )
        friction_term = 0
        if request.current_weights is not None and slippage_frac > 0.0:
            w_curr = np.array([float(request.current_weights.get(t, 0.0)) for t in tickers], dtype=float)
            c_sum = float(w_curr.sum())
            if c_sum > 1e-12:
                w_curr = w_curr / c_sum
            # Apply turnover friction cost directly in annualized return units.
            friction_term = slippage_frac * cp.norm1(w - w_curr)

        risk_term = 0.5 * delta * cp.quad_form(w, cp.psd_wrap(cov_np))
        objective = cp.Maximize(mu_vec @ w - risk_term - friction_term)
        prob = cp.Problem(objective, constraints)
        status, ok = _solve_cvxpy(prob)
        if ok and w.value is not None:
            return np.asarray(w.value, dtype=float), status, notes
        return None, status, notes

    # Attempt 1: Full strict constraints
    w_sol, status, notes = _attempt(use_taa=enforce_taa_corridor, use_vol=True)

    # Attempt 2: If TAA corridor conflicted with strict bounds/vol cap, relax TAA corridor cleanly
    if w_sol is None and enforce_taa_corridor:
        w_sol, status, notes = _attempt(use_taa=False, use_vol=True)
        if w_sol is not None:
            notes.append(
                ConstraintEnforcementNote(
                    constraint_name="TAA Tilt Corridor",
                    status="RELAXED_INFEASIBLE",
                    detail="Relaxed TAA departure corridor to satisfy hard bounds and volatility cap.",
                )
            )

    # Attempt 3: If vol cap is mathematically below achievable GMV, solve GMV and flag clearly
    if w_sol is None:
        gmv_res = solve_gmv(request)
        w_sol = np.array([gmv_res.weights[t] for t in tickers], dtype=float)
        status = "RELAXED_TO_GMV"
        notes = [
            *gmv_res.constraint_notes,
            ConstraintEnforcementNote(
                constraint_name="Volatility Ceiling (SOCP)",
                status="RELAXED_INFEASIBLE",
                detail=(
                    f"Target cap ({request.spec.max_volatility:.2%}) is below achievable GMV "
                    f"volatility ({gmv_res.annualized_vol:.2%}); fell back to constrained GMV."
                )
                if request.spec.max_volatility is not None
                else "Fell back to constrained GMV due to tight constraint infeasibility.",
            ),
        ]

    return _finalize_result(
        method=method,
        tickers=tickers,
        weights_np=w_sol,
        eval_mu=mu_series,
        cov_ann=cov_ann,
        request=request,
        notes=notes,
        bl_diagnostics=bl_diagnostics,
        solver_status=status,
        start_time=start_time,
    )


def solve_bl_mvo(request: OptimizationRequest) -> SolverResult:
    """1. Reverse MVO equilibrium prior + 4-Spoke Signal Bus views -> Constrained MVO."""
    t0 = time.perf_counter()
    _, cov_ann, _ = _estimate_stats(request)
    tickers = request.tickers
    delta = request.risk_aversion_delta or infer_risk_aversion_delta(request.spec)
    prior_w = request.policy_prior_weights or build_policy_prior_weights(
        tickers=tickers,
        asset_metadata=request.asset_metadata,
        spec=request.spec,
    )
    implied_pi = compute_reverse_mvo_prior(
        cov_ann=cov_ann,
        prior_weights=prior_w,
        risk_aversion_delta=delta,
        rf=request.risk_free_rate,
    )
    views = translate_signals_to_views(
        tickers=tickers,
        asset_metadata=request.asset_metadata,
        snapshot=request.signal_snapshot,
        spec=request.spec,
        implied_pi=implied_pi,
        cov_ann=cov_ann,
        tau=DEFAULT_TAU,
    )
    post_mu, post_cov = compute_black_litterman_posterior(
        cov_ann=cov_ann,
        implied_pi=implied_pi,
        views=views,
        tau=DEFAULT_TAU,
    )
    deltas = {t: float(post_mu[t] - implied_pi[t]) for t in tickers}
    taa_scale = min(max(request.spec.taa_tilt_budget_pct / 10.0, 0.0), 1.5)
    diag = BlackLittermanDiagnostics(
        risk_aversion_delta=delta,
        tau=DEFAULT_TAU,
        prior_weights={t: round(float(prior_w.get(t, 0.0)), 6) for t in tickers},
        implied_returns_pi={t: round(float(implied_pi[t]), 6) for t in tickers},
        posterior_returns_mu={t: round(float(post_mu[t]), 6) for t in tickers},
        return_deltas={t: round(float(deltas[t]), 6) for t in tickers},
        views=views,
        taa_scale_factor=round(taa_scale, 3),
    )

    # When TAA budget is 0 (or zero views generated), lock closely to equilibrium prior unless unconstrained.
    return _solve_mvo_utility(
        request=request,
        method=SolverMethod.BL_MVO,
        mu_series=pd.Series(post_mu),
        cov_ann=post_cov,
        prior_weights=prior_w,
        bl_diagnostics=diag,
        enforce_taa_corridor=(request.spec.taa_tilt_budget_pct > 0.0 and bool(views)),
        start_time=t0,
    )


def solve_classic_mvo(request: OptimizationRequest) -> SolverResult:
    """2. Shrinkage historical expected returns and covariance -> Constrained MVO."""
    t0 = time.perf_counter()
    mean_ann, cov_ann, _ = _estimate_stats(request)
    return _solve_mvo_utility(
        request=request,
        method=SolverMethod.CLASSIC_MVO,
        mu_series=mean_ann,
        cov_ann=cov_ann,
        prior_weights=None,
        bl_diagnostics=None,
        enforce_taa_corridor=False,
        start_time=t0,
    )


def solve_gmv(request: OptimizationRequest) -> SolverResult:
    """3. Global Minimum Variance (convex QP in CVXPY)."""
    t0 = time.perf_counter()
    mean_ann, cov_ann, _ = _estimate_stats(request)
    tickers = request.tickers
    n = len(tickers)
    cov_np = cov_ann.reindex(index=tickers, columns=tickers).to_numpy(dtype=float)
    cov_np = 0.5 * (cov_np + cov_np.T)
    slippage_frac = float(request.spec.est_slippage_bps) / 10_000.0

    w = cp.Variable(n)
    # Exclude vol ceiling in GMV so we discover the true feasible minimum-variance floor.
    constraints, lows, highs, notes = _build_convex_constraints(
        w=w,
        tickers=tickers,
        cov_np=cov_np,
        request=request,
        enforce_taa_corridor=False,
        enforce_vol_cap=False,
    )
    friction_term = 0
    if request.current_weights is not None and slippage_frac > 0.0:
        w_curr = np.array([float(request.current_weights.get(t, 0.0)) for t in tickers], dtype=float)
        if float(w_curr.sum()) > 1e-12:
            w_curr = w_curr / float(w_curr.sum())
        friction_term = slippage_frac * cp.norm1(w - w_curr)

    prob = cp.Problem(cp.Minimize(0.5 * cp.quad_form(w, cp.psd_wrap(cov_np)) + friction_term), constraints)
    status, ok = _solve_cvxpy(prob)
    if ok and w.value is not None:
        w_sol = np.asarray(w.value, dtype=float)
    else:
        w_sol = _project_bounded_simplex_arrays(np.full(n, 1.0 / n), lows, highs)
        status = "FALLBACK_EQUAL"

    ann_vol = float(np.sqrt(max(float(w_sol @ cov_np @ w_sol), 0.0)))
    if request.spec.max_volatility is not None:
        if ann_vol <= request.spec.max_volatility + 1e-4:
            notes.append(
                ConstraintEnforcementNote(
                    constraint_name="Volatility Ceiling",
                    status="ENFORCED",
                    detail=f"GMV volatility ({ann_vol:.2%}) satisfies cap ({request.spec.max_volatility:.2%})",
                )
            )
        else:
            notes.append(
                ConstraintEnforcementNote(
                    constraint_name="Volatility Ceiling",
                    status="POST_CHECK_FLAG",
                    detail=f"GMV floor ({ann_vol:.2%}) exceeds IPS cap ({request.spec.max_volatility:.2%})",
                )
            )

    return _finalize_result(
        method=SolverMethod.GMV,
        tickers=tickers,
        weights_np=w_sol,
        eval_mu=mean_ann,
        cov_ann=cov_ann,
        request=request,
        notes=notes,
        bl_diagnostics=None,
        solver_status=status,
        start_time=t0,
    )


def solve_risk_parity(request: OptimizationRequest) -> SolverResult:
    """4. Equal Risk Contribution (Spinu 2013 convex log-barrier formulation in CVXPY)."""
    t0 = time.perf_counter()
    mean_ann, cov_ann, _ = _estimate_stats(request)
    tickers = request.tickers
    n = len(tickers)
    cov_np = cov_ann.reindex(index=tickers, columns=tickers).to_numpy(dtype=float)
    cov_np = 0.5 * (cov_np + cov_np.T)
    lows, highs = request.spec.resolve_bounds(tickers)

    active_idx = [i for i in range(n) if highs[i] > 1e-12]
    m = len(active_idx)
    notes: list[ConstraintEnforcementNote] = []

    if m < 2:
        w_sol = _project_bounded_simplex_arrays(np.full(n, 1.0 / n), lows, highs)
        status = "TRIVIAL"
    else:
        sub_cov = cov_np[np.ix_(active_idx, active_idx)]
        sub_cov = 0.5 * (sub_cov + sub_cov.T) + 1e-10 * np.eye(m)

        # Spinu (2013): min 0.5 * y^T Sigma y - (1/m) sum(log(y_i)) s.t. y > 0 -> w = y / sum(y)
        y = cp.Variable(m, pos=True)
        obj = cp.Minimize(0.5 * cp.quad_form(y, cp.psd_wrap(sub_cov)) - (1.0 / m) * cp.sum(cp.log(y)))
        prob = cp.Problem(obj)
        status, ok = _solve_cvxpy(prob)

        w_erc = np.zeros(n, dtype=float)
        if ok and y.value is not None and np.all(np.isfinite(y.value)):
            y_pos = np.maximum(np.asarray(y.value, dtype=float), 1e-12)
            w_sub = y_pos / float(np.sum(y_pos))
            for pos, orig_i in enumerate(active_idx):
                w_erc[orig_i] = w_sub[pos]
        else:
            # Inverse-volatility fallback if log-barrier fails numerically
            vols = np.sqrt(np.maximum(np.diag(sub_cov), 1e-10))
            inv_v = (1.0 / vols) / np.sum(1.0 / vols)
            for pos, orig_i in enumerate(active_idx):
                w_erc[orig_i] = inv_v[pos]
            status = "FALLBACK_INV_VOL"

        # Check whether raw ERC already satisfies box bounds, liquidity, satellite cap, and vol cap.
        liq_idx, sat_idx = _asset_group_indices(tickers, request)
        sat_cap_frac = max(request.spec.satellite_sleeve_cap_pct / 100.0, 0.0)
        erc_vol = float(np.sqrt(max(float(w_erc @ cov_np @ w_erc), 0.0)))

        bounds_ok = bool(np.all(w_erc >= lows - 1e-5) and np.all(w_erc <= highs + 1e-5))
        liq_ok = (not liq_idx) or (request.spec.min_liquidity_pct <= 1e-9) or (float(w_erc[liq_idx].sum()) >= request.spec.min_liquidity_pct - 1e-4)
        sat_ok = (not sat_idx) or (float(w_erc[sat_idx].sum()) <= sat_cap_frac + 1e-4)
        vol_ok = (request.spec.max_volatility is None) or (erc_vol <= request.spec.max_volatility + 1e-4)

        if bounds_ok and liq_ok and sat_ok and vol_ok:
            w_sol = w_erc
            notes.append(
                ConstraintEnforcementNote(
                    constraint_name="Equal Risk Contribution",
                    status="ENFORCED",
                    detail="Unconstrained Spinu ERC solution satisfies all IPS bounds and risk caps exactly.",
                )
            )
        else:
            # Minimum L2-distance convex projection of ERC weights onto the full feasible IPS polytope.
            w_var = cp.Variable(n)
            proj_cons, _, _, proj_notes = _build_convex_constraints(
                w=w_var,
                tickers=tickers,
                cov_np=cov_np,
                request=request,
                enforce_taa_corridor=False,
                enforce_vol_cap=True,
            )
            proj_prob = cp.Problem(cp.Minimize(cp.sum_squares(w_var - w_erc)), proj_cons)
            proj_status, proj_ok = _solve_cvxpy(proj_prob)
            if proj_ok and w_var.value is not None:
                w_sol = np.asarray(w_var.value, dtype=float)
                notes.extend(proj_notes)
                notes.append(
                    ConstraintEnforcementNote(
                        constraint_name="ERC Feasibility Projection",
                        status="POST_CHECK_FLAG",
                        detail="Projected raw ERC weights onto tight IPS bounds/vol cap (risk parity slightly perturbed).",
                    )
                )
                status = f"{status}_PROJECTED"
            else:
                w_sol = _project_bounded_simplex_arrays(w_erc, lows, highs)
                notes.append(
                    ConstraintEnforcementNote(
                        constraint_name="ERC Feasibility Projection",
                        status="POST_CHECK_FLAG",
                        detail="Clamped ERC weights to box bounds; IPS vol cap may remain binding.",
                    )
                )

    return _finalize_result(
        method=SolverMethod.RISK_PARITY,
        tickers=tickers,
        weights_np=w_sol,
        eval_mu=mean_ann,
        cov_ann=cov_ann,
        request=request,
        notes=notes,
        bl_diagnostics=None,
        solver_status=status,
        start_time=t0,
    )


def _quasi_diagonalize(link: np.ndarray) -> list[int]:
    """Order leaf indices from a SciPy hierarchical clustering linkage matrix."""
    link_int = link.astype(int)
    sort_ix = pd.Series([link_int[-1, 0], link_int[-1, 1]])
    num_items = int(link_int[-1, 3])
    while sort_ix.max() >= num_items:
        sort_ix.index = pd.Index(range(0, sort_ix.shape[0] * 2, 2))
        df0 = sort_ix[sort_ix >= num_items]
        i = df0.index
        j = df0.values - num_items
        sort_ix[i] = link_int[j, 0]
        df1 = pd.Series(link_int[j, 1], index=i + 1)
        sort_ix = pd.concat([sort_ix, df1]).sort_index()
        sort_ix.index = pd.Index(range(sort_ix.shape[0]))
    return sort_ix.tolist()


def _cluster_variance(cov: np.ndarray, items: list[int]) -> float:
    sub = cov[np.ix_(items, items)]
    diag = np.maximum(np.diag(sub), 1e-12)
    ivp = (1.0 / diag) / float(np.sum(1.0 / diag))
    return float(ivp @ sub @ ivp)


def _recursive_bisection(cov: np.ndarray, sorted_ix: list[int]) -> np.ndarray:
    n = cov.shape[0]
    w = np.ones(n, dtype=float)
    clusters: list[list[int]] = [sorted_ix]
    while clusters:
        next_clusters: list[list[int]] = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            split = len(cluster) // 2
            left = cluster[:split]
            right = cluster[split:]
            var_l = _cluster_variance(cov, left)
            var_r = _cluster_variance(cov, right)
            alpha = 1.0 - var_l / max(var_l + var_r, 1e-12)
            w[left] *= alpha
            w[right] *= 1.0 - alpha
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters
    return w / max(float(w.sum()), 1e-12)


def solve_hrp(request: OptimizationRequest) -> SolverResult:
    """5. Lopez de Prado Hierarchical Risk Parity (correlation clustering + recursive bisection)."""
    t0 = time.perf_counter()
    mean_ann, cov_ann, corr = _estimate_stats(request)
    tickers = request.tickers
    n = len(tickers)
    cov_np = cov_ann.reindex(index=tickers, columns=tickers).to_numpy(dtype=float)
    corr_np = corr.reindex(index=tickers, columns=tickers).to_numpy(dtype=float)
    lows, highs = request.spec.resolve_bounds(tickers)

    active_idx = [i for i in range(n) if highs[i] > 1e-12]
    m = len(active_idx)
    notes: list[ConstraintEnforcementNote] = []

    w_hrp = np.zeros(n, dtype=float)
    if m <= 1:
        w_hrp = _project_bounded_simplex_arrays(np.full(n, 1.0 / n), lows, highs)
    elif m == 2:
        sub_cov = cov_np[np.ix_(active_idx, active_idx)]
        diag = np.maximum(np.diag(sub_cov), 1e-12)
        ivp = (1.0 / diag) / np.sum(1.0 / diag)
        for pos, orig_i in enumerate(active_idx):
            w_hrp[orig_i] = ivp[pos]
    else:
        sub_corr = np.clip(corr_np[np.ix_(active_idx, active_idx)], -1.0, 1.0)
        np.fill_diagonal(sub_corr, 1.0)
        dist = np.sqrt(np.maximum(0.5 * (1.0 - sub_corr), 0.0))
        np.fill_diagonal(dist, 0.0)
        condensed = squareform(0.5 * (dist + dist.T), checks=False)
        link = linkage(condensed, method="single")
        order = _quasi_diagonalize(link)
        sub_cov = cov_np[np.ix_(active_idx, active_idx)]
        w_sub = _recursive_bisection(sub_cov, order)
        for pos, orig_i in enumerate(active_idx):
            w_hrp[orig_i] = w_sub[pos]

    # Clamp HRP weights onto IPS box bounds (preserving HRP structure without convex distortion).
    w_clamped = _project_bounded_simplex_arrays(w_hrp, lows, highs)

    # Check liquidity, satellite cap, and volatility ceiling transparently via POST_CHECK_FLAG.
    liq_idx, sat_idx = _asset_group_indices(tickers, request)
    sat_cap_frac = max(request.spec.satellite_sleeve_cap_pct / 100.0, 0.0)
    clamped_vol = float(np.sqrt(max(float(w_clamped @ cov_np @ w_clamped), 0.0)))

    notes.append(
        ConstraintEnforcementNote(
            constraint_name="HRP Box Bounds",
            status="ENFORCED",
            detail="Bounded simplex clamping applied after recursive inverse-variance bisection.",
        )
    )
    if request.spec.min_liquidity_pct > 1e-9 and liq_idx:
        liq_alloc = float(w_clamped[liq_idx].sum())
        if liq_alloc < request.spec.min_liquidity_pct - 1e-4:
            notes.append(
                ConstraintEnforcementNote(
                    constraint_name="Liquidity Sleeve Floor",
                    status="POST_CHECK_FLAG",
                    detail=f"HRP liquid sleeve is {liq_alloc:.1%} (below IPS floor {request.spec.min_liquidity_pct:.1%}).",
                )
            )
    if sat_idx:
        sat_alloc = float(w_clamped[sat_idx].sum())
        if sat_alloc > sat_cap_frac + 1e-4:
            notes.append(
                ConstraintEnforcementNote(
                    constraint_name="Satellite Sleeve Cap",
                    status="POST_CHECK_FLAG",
                    detail=f"HRP satellite sleeve is {sat_alloc:.1%} (above IPS cap {sat_cap_frac:.1%}).",
                )
            )
    if request.spec.max_volatility is not None:
        if clamped_vol > request.spec.max_volatility + 1e-4:
            notes.append(
                ConstraintEnforcementNote(
                    constraint_name="Volatility Ceiling",
                    status="POST_CHECK_FLAG",
                    detail=f"HRP realized vol ({clamped_vol:.2%}) exceeds IPS cap ({request.spec.max_volatility:.2%}).",
                )
            )
        else:
            notes.append(
                ConstraintEnforcementNote(
                    constraint_name="Volatility Ceiling",
                    status="ENFORCED",
                    detail=f"HRP volatility ({clamped_vol:.2%}) is within IPS cap ({request.spec.max_volatility:.2%}).",
                )
            )

    return _finalize_result(
        method=SolverMethod.HRP,
        tickers=tickers,
        weights_np=w_clamped,
        eval_mu=mean_ann,
        cov_ann=cov_ann,
        request=request,
        notes=notes,
        bl_diagnostics=None,
        solver_status="OPTIMAL",
        start_time=t0,
    )


def solve_reverse_mvo(request: OptimizationRequest) -> SolverResult:
    """6. Policy SAA equilibrium weights + Reverse MVO implied returns Pi & risk decomposition."""
    t0 = time.perf_counter()
    _, cov_ann, _ = _estimate_stats(request)
    tickers = request.tickers
    delta = request.risk_aversion_delta or infer_risk_aversion_delta(request.spec)
    prior_w = request.policy_prior_weights or build_policy_prior_weights(
        tickers=tickers,
        asset_metadata=request.asset_metadata,
        spec=request.spec,
    )
    implied_pi = compute_reverse_mvo_prior(
        cov_ann=cov_ann,
        prior_weights=prior_w,
        risk_aversion_delta=delta,
        rf=request.risk_free_rate,
    )
    diag = BlackLittermanDiagnostics(
        risk_aversion_delta=delta,
        tau=DEFAULT_TAU,
        prior_weights={t: round(float(prior_w.get(t, 0.0)), 6) for t in tickers},
        implied_returns_pi={t: round(float(implied_pi[t]), 6) for t in tickers},
        posterior_returns_mu={t: round(float(implied_pi[t]), 6) for t in tickers},
        return_deltas={t: 0.0 for t in tickers},
        views=[],
        taa_scale_factor=0.0,
    )
    w_np = np.array([float(prior_w.get(t, 0.0)) for t in tickers], dtype=float)
    cov_np = cov_ann.reindex(index=tickers, columns=tickers).to_numpy(dtype=float)
    ann_vol = float(np.sqrt(max(float(w_np @ cov_np @ w_np), 0.0)))

    notes = [
        ConstraintEnforcementNote(
            constraint_name="Policy Equilibrium SAA",
            status="ENFORCED",
            detail=f"Zero tactical views applied; Reverse MVO delta={delta:.2f} (implied equilibrium Pi).",
        )
    ]
    if request.spec.max_volatility is not None and ann_vol > request.spec.max_volatility + 1e-4:
        notes.append(
            ConstraintEnforcementNote(
                constraint_name="Volatility Ceiling",
                status="POST_CHECK_FLAG",
                detail=f"Policy SAA vol ({ann_vol:.2%}) exceeds IPS cap ({request.spec.max_volatility:.2%}).",
            )
        )

    return _finalize_result(
        method=SolverMethod.REVERSE_MVO,
        tickers=tickers,
        weights_np=w_np,
        eval_mu=pd.Series(implied_pi),
        cov_ann=cov_ann,
        request=request,
        notes=notes,
        bl_diagnostics=diag,
        solver_status="OPTIMAL",
        start_time=t0,
    )


SOLVER_REGISTRY: dict[SolverMethod, SolverCallable] = {
    SolverMethod.BL_MVO: solve_bl_mvo,
    SolverMethod.CLASSIC_MVO: solve_classic_mvo,
    SolverMethod.GMV: solve_gmv,
    SolverMethod.RISK_PARITY: solve_risk_parity,
    SolverMethod.HRP: solve_hrp,
    SolverMethod.REVERSE_MVO: solve_reverse_mvo,
}
