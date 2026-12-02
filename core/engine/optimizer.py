"""Pure stateless constrained mean-variance optimizer, Ledoit-Wolf shrinkage, and Monte Carlo."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from core.engine.contracts import (
    ConstraintSpec,
    PortfolioResult,
    ReturnStats,
    SensitivityResult,
)
from core.engine.data import DataValidationError, slice_price_bundle

TRADING_DAYS = 252
DEFAULT_MC_PORTFOLIOS = 5000
FRONTIER_POINTS = 40
_BOUND_TOL = 1e-8


class OptimizationError(ValueError):
    """Raised when portfolio constraints are infeasible or optimization fails."""


def validate_weight_bounds(n_assets: int, min_weight: float, max_weight: float) -> None:
    """Ensure uniform long-only weight bounds admit a feasible fully invested portfolio."""
    lows = np.full(n_assets, min_weight, dtype=float)
    highs = np.full(n_assets, max_weight, dtype=float)
    validate_bounds_arrays(lows, highs)


def validate_bounds_arrays(lows: np.ndarray, highs: np.ndarray) -> None:
    """Ensure per-asset long-only bounds [lows_i, highs_i] admit a feasible portfolio summing to 1."""
    n_assets = len(lows)
    if n_assets < 2:
        raise OptimizationError("At least 2 assets are required for portfolio optimization.")
    if np.any(lows < -1e-12) or np.any(highs > 1.0 + 1e-12):
        raise OptimizationError("Weight bounds must stay within [0%, 100%] for long-only portfolios.")
    if np.any(lows > highs + 1e-12):
        raise OptimizationError("One or more assets have a minimum weight exceeding its maximum weight.")
    min_sum = float(np.sum(lows))
    max_sum = float(np.sum(highs))
    if min_sum > 1.0 + 1e-9:
        raise OptimizationError(
            f"Infeasible minimum weights: sum of floors is {min_sum:.1%} > 100.0%. "
            "Lower minimum weights or adjust the universe."
        )
    if max_sum < 1.0 - 1e-9:
        raise OptimizationError(
            f"Infeasible maximum weights: sum of caps is {max_sum:.1%} < 100.0%. "
            "Raise maximum weights or add eligible assets."
        )


def ledoit_wolf_covariance(daily_returns: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Compute the Ledoit-Wolf (2004) analytically shrunk annualized covariance matrix.

    Shrinks the sample covariance matrix toward the scaled identity target mu * I,
    reducing estimation error and extreme corner allocations in Markowitz MVO.
    """
    x = daily_returns.to_numpy(dtype=float)
    n_obs, n_assets = x.shape
    if n_obs < 2:
        raise OptimizationError("Insufficient observations for Ledoit-Wolf covariance estimation.")

    xc = x - np.mean(x, axis=0, keepdims=True)
    sample_cov = (xc.T @ xc) / n_obs
    mu = float(np.trace(sample_cov) / n_assets)
    target = mu * np.eye(n_assets)

    delta_sq = float(np.sum((sample_cov - target) ** 2) / n_assets)
    if delta_sq <= 1e-16:
        shrunk_daily = sample_cov
        shrinkage = 0.0
    else:
        # Vectorized computation of sum_t ||x_t x_t^T - S||_F^2 without building T p x p matrices.
        sq_norms = np.sum(xc**2, axis=1)
        term1 = float(np.mean(sq_norms**2))
        term2 = float(np.sum(sample_cov**2))
        beta_bar_sq = max((term1 - term2) / (n_obs * n_assets), 0.0)
        beta_sq = min(beta_bar_sq, delta_sq)
        shrinkage = float(np.clip(beta_sq / delta_sq, 0.0, 1.0))
        shrunk_daily = (1.0 - shrinkage) * sample_cov + shrinkage * target

    # Ensure exact symmetry and numerical positive semi-definiteness before annualizing.
    shrunk_daily = 0.5 * (shrunk_daily + shrunk_daily.T)
    ann_cov = pd.DataFrame(
        shrunk_daily * TRADING_DAYS,
        index=daily_returns.columns,
        columns=daily_returns.columns,
    )
    return ann_cov, shrinkage


def compute_return_stats(
    asset_prices: pd.DataFrame,
    use_ledoit_wolf: bool = False,
) -> ReturnStats:
    """Compute daily simple returns, annualized expected returns, covariance, and correlation."""
    daily_returns = asset_prices.pct_change().dropna(how="any")
    if daily_returns.empty or len(daily_returns) < 2:
        raise OptimizationError("Insufficient return observations to compute covariance matrix.")

    mean_returns = daily_returns.mean() * TRADING_DAYS
    if use_ledoit_wolf:
        cov_matrix, shrinkage = ledoit_wolf_covariance(daily_returns)
    else:
        cov_matrix = daily_returns.cov() * TRADING_DAYS
        shrinkage = 0.0
    corr_matrix = daily_returns.corr()

    return ReturnStats(
        tickers=list(asset_prices.columns),
        daily_returns=daily_returns,
        mean_returns=mean_returns,
        cov_matrix=cov_matrix,
        corr_matrix=corr_matrix,
        shrinkage_delta=shrinkage,
    )


def _portfolio_stats(
    weights: np.ndarray,
    mu: np.ndarray,
    cov: np.ndarray,
    risk_free_rate: float,
) -> tuple[float, float, float]:
    """Return annualized (expected_return, volatility, sharpe_ratio) for a weight vector."""
    exp_ret = float(weights @ mu)
    variance = max(float(weights @ cov @ weights), 0.0)
    vol = float(np.sqrt(variance))
    sharpe = float((exp_ret - risk_free_rate) / vol) if vol > 1e-12 else 0.0
    return exp_ret, vol, sharpe


def _project_bounded_simplex_arrays(
    vectors: np.ndarray,
    lows: np.ndarray,
    highs: np.ndarray,
) -> np.ndarray:
    """Project rows onto {w : sum(w) = 1, lows_i <= w_i <= highs_i} via exact bisection."""
    single = vectors.ndim == 1
    arr = np.atleast_2d(np.asarray(vectors, dtype=float))
    lo = np.asarray(lows, dtype=float)[None, :]
    hi = np.asarray(highs, dtype=float)[None, :]

    tau_low = np.min(arr - hi, axis=1, keepdims=True) - 1.0
    tau_high = np.max(arr - lo, axis=1, keepdims=True) + 1.0

    for _ in range(56):
        tau_mid = 0.5 * (tau_low + tau_high)
        clipped_sum = np.sum(np.clip(arr - tau_mid, lo, hi), axis=1, keepdims=True)
        tau_low = np.where(clipped_sum > 1.0, tau_mid, tau_low)
        tau_high = np.where(clipped_sum <= 1.0, tau_mid, tau_high)

    projected = np.clip(arr - 0.5 * (tau_low + tau_high), lo, hi)
    return projected[0] if single else projected


def _project_bounded_simplex(vectors: np.ndarray, low: float, high: float) -> np.ndarray:
    """Uniform-bounds wrapper for bounded simplex projection."""
    n = vectors.shape[-1]
    return _project_bounded_simplex_arrays(
        vectors,
        np.full(n, low, dtype=float),
        np.full(n, high, dtype=float),
    )


def _greedy_extreme_weights_arrays(
    mu: np.ndarray,
    lows: np.ndarray,
    highs: np.ndarray,
    maximize: bool,
) -> np.ndarray:
    """Solve max/min w^T mu over {sum(w)=1, lows <= w <= highs} analytically via greedy fill."""
    weights = lows.astype(float).copy()
    remaining = max(0.0, 1.0 - float(np.sum(weights)))
    capacities = np.maximum(0.0, highs - lows)

    order = np.argsort(-mu if maximize else mu)
    for idx in order:
        if remaining <= 1e-15:
            break
        add = min(float(capacities[idx]), remaining)
        weights[idx] += add
        remaining -= add

    return _project_bounded_simplex_arrays(weights, lows, highs)


def _greedy_extreme_weights(
    mu: np.ndarray,
    min_weight: float,
    max_weight: float,
    maximize: bool,
) -> np.ndarray:
    n = len(mu)
    return _greedy_extreme_weights_arrays(
        mu,
        np.full(n, min_weight, dtype=float),
        np.full(n, max_weight, dtype=float),
        maximize=maximize,
    )


def get_feasible_return_range(
    stats: ReturnStats,
    min_weight: float,
    max_weight: float,
    spec: ConstraintSpec | None = None,
) -> tuple[float, float]:
    """Return the feasible (min_return, max_return) under scalar bounds or a ConstraintSpec."""
    if spec is not None:
        lows, highs = spec.resolve_bounds(stats.tickers)
    else:
        n = len(stats.tickers)
        lows = np.full(n, min_weight, dtype=float)
        highs = np.full(n, max_weight, dtype=float)
    validate_bounds_arrays(lows, highs)

    mu = stats.mean_returns.to_numpy(dtype=float)
    w_min = _greedy_extreme_weights_arrays(mu, lows, highs, maximize=False)
    w_max = _greedy_extreme_weights_arrays(mu, lows, highs, maximize=True)
    return float(w_min @ mu), float(w_max @ mu)


def _sample_bounded_weights_arrays(
    n_portfolios: int,
    lows: np.ndarray,
    highs: np.ndarray,
    seed: int = 42,
    liquid_mask: np.ndarray | None = None,
    min_liquidity_pct: float = 0.0,
) -> np.ndarray:
    """Generate feasible random weights spanning interior and boundary regions."""
    n_assets = len(lows)
    rng = np.random.default_rng(seed)
    if np.all(np.abs(highs - lows) <= 1e-12):
        fixed = _project_bounded_simplex_arrays(lows, lows, highs)
        return np.tile(fixed, (n_portfolios, 1))

    alphas = (0.35, 1.0, 2.5)
    accepted_chunks: list[np.ndarray] = []
    accepted_count = 0

    for attempt in range(12):
        needed = n_portfolios - accepted_count
        if needed <= 0:
            break
        batch_size = min(max(needed * 3, 2000), 60000)
        alpha = alphas[attempt % len(alphas)]
        raw = rng.dirichlet(np.full(n_assets, alpha), size=batch_size)
        valid_mask = (raw >= lows[None, :] - 1e-12).all(axis=1) & (
            raw <= highs[None, :] + 1e-12
        ).all(axis=1)
        if liquid_mask is not None and min_liquidity_pct > 1e-9 and liquid_mask.any():
            valid_mask &= raw[:, liquid_mask].sum(axis=1) >= min_liquidity_pct - 1e-9

        valid = raw[valid_mask]
        if len(valid) > 0:
            take = valid[:needed]
            accepted_chunks.append(take)
            accepted_count += len(take)

    if accepted_count < n_portfolios:
        remaining = n_portfolios - accepted_count
        spread = np.maximum(highs - lows, 1e-6)
        raw_extra = rng.uniform(
            lows[None, :] - 0.5 * spread[None, :],
            highs[None, :] + 0.5 * spread[None, :],
            size=(remaining, n_assets),
        )
        projected = _project_bounded_simplex_arrays(raw_extra, lows, highs)
        accepted_chunks.append(projected)

    weights = np.vstack(accepted_chunks)[:n_portfolios]
    return _project_bounded_simplex_arrays(weights, lows, highs)


def run_monte_carlo(
    stats: ReturnStats,
    risk_free_rate: float,
    min_weight: float,
    max_weight: float,
    n_portfolios: int = DEFAULT_MC_PORTFOLIOS,
    seed: int = 42,
    spec: ConstraintSpec | None = None,
) -> pd.DataFrame:
    """Simulate random feasible portfolios within bounds and return their risk/return cloud."""
    if spec is not None:
        lows, highs = spec.resolve_bounds(stats.tickers)
        liquid_mask = spec.liquid_mask(stats.tickers)
        min_liq = spec.min_liquidity_pct
    else:
        n = len(stats.tickers)
        lows = np.full(n, min_weight, dtype=float)
        highs = np.full(n, max_weight, dtype=float)
        liquid_mask = None
        min_liq = 0.0

    validate_bounds_arrays(lows, highs)
    mu = stats.mean_returns.to_numpy(dtype=float)
    cov = stats.cov_matrix.to_numpy(dtype=float)

    weights = _sample_bounded_weights_arrays(
        n_portfolios=n_portfolios,
        lows=lows,
        highs=highs,
        seed=seed,
        liquid_mask=liquid_mask,
        min_liquidity_pct=min_liq,
    )

    returns = weights @ mu
    variances = np.maximum(np.einsum("ij,jk,ik->i", weights, cov, weights), 0.0)
    volatilities = np.sqrt(variances)
    sharpes = np.where(volatilities > 1e-12, (returns - risk_free_rate) / volatilities, 0.0)

    df = pd.DataFrame(
        {
            "return": returns,
            "volatility": volatilities,
            "sharpe": sharpes,
        }
    )

    if spec is not None and spec.max_volatility is not None:
        within_vol = df["volatility"] <= spec.max_volatility + 1e-6
        if within_vol.sum() >= 50:
            df = df.loc[within_vol].reset_index(drop=True)

    return df


def _empirical_cvar_loss(weights: np.ndarray, daily_returns_matrix: np.ndarray) -> float:
    """Return positive magnitude of daily 95% Historical CVaR loss (e.g., 0.025 for -2.5%)."""
    port_r = daily_returns_matrix @ weights
    var_95 = float(np.percentile(port_r, 5.0))
    tail = port_r[port_r <= var_95]
    cvar = float(np.mean(tail)) if len(tail) > 0 else var_95
    return max(-cvar, 0.0)


def _to_result(
    name: str,
    weights: np.ndarray,
    stats: ReturnStats,
    risk_free_rate: float,
    binding_constraints: tuple[str, ...] = (),
) -> PortfolioResult:
    mu = stats.mean_returns.to_numpy(dtype=float)
    cov = stats.cov_matrix.to_numpy(dtype=float)
    exp_ret, vol, sharpe = _portfolio_stats(weights, mu, cov, risk_free_rate)
    return PortfolioResult(
        name=name,
        weights=pd.Series(weights, index=stats.tickers, name=name),
        expected_return=exp_ret,
        volatility=vol,
        sharpe_ratio=sharpe,
        binding_constraints=binding_constraints,
    )


def _build_spec_constraints(
    stats: ReturnStats,
    spec: ConstraintSpec,
    include_risk_caps: bool = True,
) -> tuple[list[dict], list[tuple[float, float]], np.ndarray, np.ndarray]:
    """Assemble SLSQP constraint dicts and per-asset bounds from a ConstraintSpec."""
    lows, highs = spec.resolve_bounds(stats.tickers)
    validate_bounds_arrays(lows, highs)

    bounds = [(float(lo), float(hi)) for lo, hi in zip(lows, highs)]
    constraints: list[dict] = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]

    liquid_mask = spec.liquid_mask(stats.tickers)
    if spec.min_liquidity_pct > 1e-9:
        if not liquid_mask.any():
            raise OptimizationError(
                f"IPS requires {spec.min_liquidity_pct:.0%} minimum liquidity sleeve, "
                "but none of the selected tickers are classified as liquid assets "
                "(e.g., SHV, SGOV, BIL, IEF, TLT, BND, AGG, GLD)."
            )
        max_liq_cap = float(highs[liquid_mask].sum())
        if max_liq_cap < spec.min_liquidity_pct - 1e-9:
            raise OptimizationError(
                f"Infeasible liquidity floor: liquid tickers can hold at most {max_liq_cap:.1%}, "
                f"below IPS minimum {spec.min_liquidity_pct:.1%}."
            )
        constraints.append(
            {
                "type": "ineq",
                "fun": lambda w, m=liquid_mask, req=spec.min_liquidity_pct: float(
                    np.sum(w[m]) - req
                ),
            }
        )

    if include_risk_caps:
        cov = stats.cov_matrix.to_numpy(dtype=float)
        if spec.max_volatility is not None:
            # Apply a 1 bps numerical safety buffer plus analytic Jacobian so SLSQP never overshoots.
            buffered_vol = max(float(spec.max_volatility) - 1e-4, 1e-6)
            max_var = float(buffered_vol**2)
            constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda w, c=cov, mv=max_var: float(mv - (w @ c @ w)),
                    "jac": lambda w, c=cov: -2.0 * (c @ w),
                }
            )
        if spec.max_cvar_95 is not None:
            ret_mat = stats.daily_returns.to_numpy(dtype=float)
            constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda w, rm=ret_mat, cap=spec.max_cvar_95: float(
                        cap - _empirical_cvar_loss(w, rm)
                    ),
                }
            )

    return constraints, bounds, lows, highs


def _check_binding_constraints(
    weights: np.ndarray,
    stats: ReturnStats,
    spec: ConstraintSpec,
) -> tuple[str, ...]:
    """Identify which IPS constraints are active/binding at the solved portfolio."""
    binding: list[str] = []
    lows, highs = spec.resolve_bounds(stats.tickers)
    cov = stats.cov_matrix.to_numpy(dtype=float)
    vol = float(np.sqrt(max(float(weights @ cov @ weights), 0.0)))

    capped = [t for i, t in enumerate(stats.tickers) if highs[i] > 0 and abs(weights[i] - highs[i]) < 2e-3]
    if capped:
        binding.append(f"Weight Cap ({', '.join(capped[:3])})")

    if spec.excluded_tickers:
        excluded_in_basket = [t for t in stats.tickers if t in set(spec.excluded_tickers)]
        if excluded_in_basket:
            binding.append(f"Excluded ({', '.join(excluded_in_basket)})")

    liquid_mask = spec.liquid_mask(stats.tickers)
    if spec.min_liquidity_pct > 1e-9 and liquid_mask.any():
        liq_alloc = float(weights[liquid_mask].sum())
        if abs(liq_alloc - spec.min_liquidity_pct) < 5e-3:
            binding.append(f"Liquidity Floor ({spec.min_liquidity_pct:.0%})")

    if spec.max_volatility is not None and vol >= spec.max_volatility - 3e-3:
        binding.append(f"Volatility Cap ({spec.max_volatility:.2%})")

    if spec.max_cvar_95 is not None:
        cvar_loss = _empirical_cvar_loss(weights, stats.daily_returns.to_numpy(dtype=float))
        if cvar_loss >= spec.max_cvar_95 - 2e-3:
            binding.append(f"95% CVaR Cap ({spec.max_cvar_95:.2%})")

    return tuple(binding)


def _build_feasible_seed_for_spec(
    stats: ReturnStats,
    lows: np.ndarray,
    highs: np.ndarray,
    spec: ConstraintSpec | None = None,
) -> np.ndarray:
    """Construct a feasible starting vector respecting box bounds and optional liquidity floor."""
    n = len(lows)
    w = _project_bounded_simplex_arrays(np.full(n, 1.0 / n), lows, highs)
    if spec is None or spec.min_liquidity_pct <= 1e-9:
        return w

    liquid_mask = spec.liquid_mask(stats.tickers)
    if not liquid_mask.any() or float(w[liquid_mask].sum()) >= spec.min_liquidity_pct:
        return w

    # Shift weight into liquid tickers first so SLSQP starts strictly inside the feasible region.
    seed = lows.copy()
    liq_need = max(0.0, spec.min_liquidity_pct - float(seed[liquid_mask].sum()))
    for idx in np.where(liquid_mask)[0]:
        if liq_need <= 1e-12:
            break
        add = min(float(highs[idx] - seed[idx]), liq_need)
        seed[idx] += add
        liq_need -= add

    rem = max(0.0, 1.0 - float(seed.sum()))
    for idx in range(n):
        if rem <= 1e-12:
            break
        add = min(float(highs[idx] - seed[idx]), rem)
        seed[idx] += add
        rem -= add

    return _project_bounded_simplex_arrays(seed, lows, highs)


def optimize_min_variance(
    stats: ReturnStats,
    risk_free_rate: float,
    min_weight: float,
    max_weight: float,
    spec: ConstraintSpec | None = None,
) -> PortfolioResult:
    """Solve the constrained Global Minimum Variance (GMV) portfolio via SLSQP."""
    if spec is not None:
        # Exclude volatility cap when finding GMV so we discover the true risk floor first.
        constraints, bounds, lows, highs = _build_spec_constraints(
            stats, spec, include_risk_caps=False
        )
        x0 = _build_feasible_seed_for_spec(stats, lows, highs, spec)
    else:
        n = len(stats.tickers)
        validate_weight_bounds(n, min_weight, max_weight)
        lows = np.full(n, min_weight, dtype=float)
        highs = np.full(n, max_weight, dtype=float)
        bounds = [(min_weight, max_weight)] * n
        constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
        x0 = _project_bounded_simplex_arrays(np.full(n, 1.0 / n), lows, highs)

    cov = stats.cov_matrix.to_numpy(dtype=float)
    res = minimize(
        fun=lambda w: float(w @ cov @ w),
        x0=x0,
        jac=lambda w: 2.0 * (cov @ w),
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )

    weights = _project_bounded_simplex_arrays(res.x if res.success else x0, lows, highs)
    binding = _check_binding_constraints(weights, stats, spec) if spec is not None else ()
    return _to_result("Min Variance", weights, stats, risk_free_rate, binding_constraints=binding)


def optimize_max_sharpe(
    stats: ReturnStats,
    risk_free_rate: float,
    min_weight: float,
    max_weight: float,
    spec: ConstraintSpec | None = None,
) -> PortfolioResult:
    """Solve the constrained Maximum Sharpe (Tangency) portfolio using multi-start SLSQP."""
    mu = stats.mean_returns.to_numpy(dtype=float)
    cov = stats.cov_matrix.to_numpy(dtype=float)

    if spec is not None:
        constraints, bounds, lows, highs = _build_spec_constraints(
            stats, spec, include_risk_caps=True
        )
        gmv = optimize_min_variance(stats, risk_free_rate, min_weight, max_weight, spec=spec)
        if spec.max_volatility is not None and gmv.volatility > spec.max_volatility + 1e-3:
            raise OptimizationError(
                f"IPS volatility cap ({spec.max_volatility:.1%}) is below the lowest achievable "
                f"portfolio volatility ({gmv.volatility:.1%}) for this asset universe."
            )
        starts = [
            gmv.weights.to_numpy(dtype=float),
            _build_feasible_seed_for_spec(stats, lows, highs, spec),
            _greedy_extreme_weights_arrays(mu, lows, highs, maximize=True),
        ]
    else:
        n = len(stats.tickers)
        validate_weight_bounds(n, min_weight, max_weight)
        lows = np.full(n, min_weight, dtype=float)
        highs = np.full(n, max_weight, dtype=float)
        bounds = [(min_weight, max_weight)] * n
        constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
        gmv = optimize_min_variance(stats, risk_free_rate, min_weight, max_weight)
        starts = [
            _project_bounded_simplex_arrays(np.full(n, 1.0 / n), lows, highs),
            gmv.weights.to_numpy(dtype=float),
            _greedy_extreme_weights_arrays(mu, lows, highs, maximize=True),
        ]

    def neg_sharpe(w: np.ndarray) -> float:
        vol = float(np.sqrt(max(w @ cov @ w, 1e-16)))
        return -float((w @ mu - risk_free_rate) / vol)

    def is_spec_feasible(w: np.ndarray) -> bool:
        if spec is None:
            return True
        if spec.max_volatility is not None:
            vol = float(np.sqrt(max(float(w @ cov @ w), 0.0)))
            if vol > spec.max_volatility + 1e-6:
                return False
        liquid_mask = spec.liquid_mask(stats.tickers)
        if spec.min_liquidity_pct > 1e-9 and liquid_mask.any():
            if float(w[liquid_mask].sum()) < spec.min_liquidity_pct - 1e-4:
                return False
        if spec.max_cvar_95 is not None:
            cvar_loss = _empirical_cvar_loss(w, stats.daily_returns.to_numpy(dtype=float))
            if cvar_loss > spec.max_cvar_95 + 1e-4:
                return False
        return True

    def enforce_vol_cap_via_gmv_blend(w: np.ndarray) -> np.ndarray:
        """Strictly eliminate residual bps vol overshoot by convexly blending toward feasible GMV."""
        if spec is None or spec.max_volatility is None:
            return w
        cur_vol = float(np.sqrt(max(float(w @ cov @ w), 0.0)))
        if cur_vol <= spec.max_volatility:
            return w
        w_gmv = gmv.weights.to_numpy(dtype=float)
        if float(np.sqrt(max(float(w_gmv @ cov @ w_gmv), 0.0))) > spec.max_volatility:
            return w_gmv
        lo_t, hi_t = 0.0, 1.0
        for _ in range(40):
            mid = 0.5 * (lo_t + hi_t)
            cand = (1.0 - mid) * w_gmv + mid * w
            if float(np.sqrt(max(float(cand @ cov @ cand), 0.0))) <= spec.max_volatility:
                lo_t = mid
            else:
                hi_t = mid
        return _project_bounded_simplex_arrays((1.0 - lo_t) * w_gmv + lo_t * w, lows, highs)

    best_weights = gmv.weights.to_numpy(dtype=float)
    best_sharpe = -np.inf

    for x0 in starts:
        res = minimize(
            fun=neg_sharpe,
            x0=x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
            options={"ftol": 1e-12, "maxiter": 600},
        )
        candidate = _project_bounded_simplex_arrays(res.x if res.success else x0, lows, highs)
        candidate = enforce_vol_cap_via_gmv_blend(candidate)
        if not is_spec_feasible(candidate):
            continue
        _, _, cand_sharpe = _portfolio_stats(candidate, mu, cov, risk_free_rate)
        if cand_sharpe > best_sharpe:
            best_sharpe = cand_sharpe
            best_weights = candidate

    best_weights = enforce_vol_cap_via_gmv_blend(best_weights)
    binding = _check_binding_constraints(best_weights, stats, spec) if spec is not None else ()
    return _to_result("Max Sharpe", best_weights, stats, risk_free_rate, binding_constraints=binding)


def optimize_target_return(
    stats: ReturnStats,
    target_return: float,
    risk_free_rate: float,
    min_weight: float,
    max_weight: float,
    initial_guess: np.ndarray | None = None,
    spec: ConstraintSpec | None = None,
) -> PortfolioResult:
    """Solve minimum-variance portfolio achieving an annualized target return."""
    if spec is not None:
        constraints, bounds, lows, highs = _build_spec_constraints(
            stats, spec, include_risk_caps=False
        )
        min_ret, max_ret = get_feasible_return_range(stats, min_weight, max_weight, spec=spec)
    else:
        n = len(stats.tickers)
        validate_weight_bounds(n, min_weight, max_weight)
        lows = np.full(n, min_weight, dtype=float)
        highs = np.full(n, max_weight, dtype=float)
        bounds = [(min_weight, max_weight)] * n
        constraints = [{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}]
        min_ret, max_ret = get_feasible_return_range(stats, min_weight, max_weight)

    if target_return < min_ret - 1e-6 or target_return > max_ret + 1e-6:
        raise OptimizationError(
            f"Target return ({target_return:.2%}) is outside the feasible range "
            f"[{min_ret:.2%}, {max_ret:.2%}] under the active constraints."
        )

    clamped_target = float(np.clip(target_return, min_ret, max_ret))
    mu = stats.mean_returns.to_numpy(dtype=float)
    cov = stats.cov_matrix.to_numpy(dtype=float)

    if spec is None and abs(clamped_target - max_ret) <= 1e-9:
        weights = _greedy_extreme_weights_arrays(mu, lows, highs, maximize=True)
        return _to_result("Target Return", weights, stats, risk_free_rate)
    if spec is None and abs(clamped_target - min_ret) <= 1e-9:
        weights = _greedy_extreme_weights_arrays(mu, lows, highs, maximize=False)
        return _to_result("Target Return", weights, stats, risk_free_rate)

    target_constraints = [
        *constraints,
        {"type": "eq", "fun": lambda w, tr=clamped_target: float(w @ mu - tr)},
    ]

    if initial_guess is not None:
        x0 = _project_bounded_simplex_arrays(initial_guess, lows, highs)
    else:
        x0 = _build_feasible_seed_for_spec(stats, lows, highs, spec)

    res = minimize(
        fun=lambda w: float(w @ cov @ w),
        x0=x0,
        jac=lambda w: 2.0 * (cov @ w),
        method="SLSQP",
        bounds=bounds,
        constraints=target_constraints,
        options={"ftol": 1e-12, "maxiter": 500},
    )

    if not res.success:
        alpha = (clamped_target - min_ret) / max(max_ret - min_ret, 1e-12)
        w_low = _greedy_extreme_weights_arrays(mu, lows, highs, maximize=False)
        w_high = _greedy_extreme_weights_arrays(mu, lows, highs, maximize=True)
        x_alt = (1.0 - alpha) * w_low + alpha * w_high
        res = minimize(
            fun=lambda w: float(w @ cov @ w),
            x0=x_alt,
            jac=lambda w: 2.0 * (cov @ w),
            method="SLSQP",
            bounds=bounds,
            constraints=target_constraints,
            options={"ftol": 1e-12, "maxiter": 500},
        )
        weights = _project_bounded_simplex_arrays(res.x if res.success else x_alt, lows, highs)
    else:
        weights = _project_bounded_simplex_arrays(res.x, lows, highs)

    binding = _check_binding_constraints(weights, stats, spec) if spec is not None else ()
    return _to_result("Target Return", weights, stats, risk_free_rate, binding_constraints=binding)


def optimize_from_constraint_spec(
    stats: ReturnStats,
    spec: ConstraintSpec,
) -> PortfolioResult:
    """Primary typed entrypoint: solve an optimal portfolio directly from a ConstraintSpec."""
    rf = spec.risk_free_rate
    if spec.objective == "Min Variance":
        return optimize_min_variance(
            stats=stats,
            risk_free_rate=rf,
            min_weight=spec.default_min_weight,
            max_weight=spec.default_max_weight,
            spec=spec,
        )
    if spec.objective == "Target Return" and spec.target_return is not None:
        return optimize_target_return(
            stats=stats,
            target_return=spec.target_return,
            risk_free_rate=rf,
            min_weight=spec.default_min_weight,
            max_weight=spec.default_max_weight,
            spec=spec,
        )
    return optimize_max_sharpe(
        stats=stats,
        risk_free_rate=rf,
        min_weight=spec.default_min_weight,
        max_weight=spec.default_max_weight,
        spec=spec,
    )


def compute_efficient_frontier(
    stats: ReturnStats,
    risk_free_rate: float,
    min_weight: float,
    max_weight: float,
    n_points: int = FRONTIER_POINTS,
    spec: ConstraintSpec | None = None,
) -> pd.DataFrame:
    """Compute a smooth n-point efficient frontier under scalar bounds or a ConstraintSpec."""
    gmv = optimize_min_variance(stats, risk_free_rate, min_weight, max_weight, spec=spec)
    _, max_ret = get_feasible_return_range(stats, min_weight, max_weight, spec=spec)

    if max_ret - gmv.expected_return <= 1e-7:
        return pd.DataFrame(
            [
                {
                    "return": gmv.expected_return,
                    "volatility": gmv.volatility,
                    "sharpe": gmv.sharpe_ratio,
                }
            ]
        )

    targets = np.linspace(gmv.expected_return, max_ret, n_points)
    rows: list[dict[str, float]] = [
        {
            "return": gmv.expected_return,
            "volatility": gmv.volatility,
            "sharpe": gmv.sharpe_ratio,
        }
    ]
    prev_weights = gmv.weights.to_numpy(dtype=float)

    for target in targets[1:]:
        try:
            port = optimize_target_return(
                stats=stats,
                target_return=float(target),
                risk_free_rate=risk_free_rate,
                min_weight=min_weight,
                max_weight=max_weight,
                initial_guess=prev_weights,
                spec=spec,
            )
        except OptimizationError:
            continue

        # Respect optional IPS volatility ceiling strictly along the constrained frontier.
        if spec is not None and spec.max_volatility is not None:
            if port.volatility > spec.max_volatility + 1e-5:
                continue

        prev_weights = port.weights.to_numpy(dtype=float)
        rows.append(
            {
                "return": port.expected_return,
                "volatility": port.volatility,
                "sharpe": port.sharpe_ratio,
            }
        )

    return pd.DataFrame(rows)


def compute_equal_weight_portfolio(
    stats: ReturnStats,
    risk_free_rate: float,
) -> PortfolioResult:
    """Compute the unconstrained 1/N equal-weight reference portfolio."""
    n = len(stats.tickers)
    weights = np.full(n, 1.0 / n, dtype=float)
    return _to_result("Equal Weight", weights, stats, risk_free_rate)


def compute_sensitivity_grid(
    history: pd.DataFrame,
    tickers: tuple[str, ...],
    min_weight: float,
    max_weight: float,
    current_rf: float,
    lookback_candidates: tuple[int, ...] = (1, 2, 3, 5, 7, 10),
    use_ledoit_wolf: bool = False,
) -> SensitivityResult:
    """Evaluate optimal Max Sharpe ratio and weights across lookback windows and risk-free rates."""
    validate_weight_bounds(len(tickers), min_weight, max_weight)

    base_rates = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
    rf_grid = sorted(
        {round(r, 4) for r in [*base_rates, float(current_rf)] if 0.0 <= r <= 0.25}
    )

    lookback_labels: list[str] = []
    sharpe_rows: list[list[float]] = []
    weights_by_cell: dict[tuple[str, float], pd.Series] = {}
    seen_start_dates: set[pd.Timestamp] = set()

    for years in lookback_candidates:
        try:
            bundle = slice_price_bundle(history=history, tickers=tickers, lookback_years=years)
        except DataValidationError:
            continue

        if bundle.start_date in seen_start_dates:
            continue
        seen_start_dates.add(bundle.start_date)

        label = f"{years}Y" if not bundle.truncated else f"{bundle.actual_years:.1f}Y (max)"
        stats = compute_return_stats(bundle.asset_prices, use_ledoit_wolf=use_ledoit_wolf)
        row_sharpes: list[float] = []

        for rf in rf_grid:
            opt = optimize_max_sharpe(
                stats=stats,
                risk_free_rate=rf,
                min_weight=min_weight,
                max_weight=max_weight,
            )
            row_sharpes.append(opt.sharpe_ratio)
            weights_by_cell[(label, rf)] = opt.weights

        lookback_labels.append(label)
        sharpe_rows.append(row_sharpes)

    sharpe_matrix = pd.DataFrame(
        sharpe_rows,
        index=lookback_labels,
        columns=[f"{rf:.2%}" for rf in rf_grid],
    )

    return SensitivityResult(
        lookback_labels=lookback_labels,
        risk_free_rates=rf_grid,
        sharpe_matrix=sharpe_matrix,
        weights_by_cell=weights_by_cell,
    )
