"""Unit tests for the pure stateless core.engine quant layer (zero Streamlit imports)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from core.engine.contracts import ConstraintSpec
from core.engine.metrics import compute_metrics, compute_portfolio_daily_returns, compute_regime_backtest
from core.engine.optimizer import (
    OptimizationError,
    compute_efficient_frontier,
    compute_return_stats,
    ledoit_wolf_covariance,
    optimize_from_constraint_spec,
    run_monte_carlo,
)


def _synthetic_prices(seed: int = 11, n_days: int = 900) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2021-01-04", periods=n_days)
    cols = ["VTI", "BND", "SGOV", "NVDA", "XOM", "SPY"]
    daily_mu = np.array([0.0005, 0.00015, 0.00016, 0.0012, 0.0004, 0.00045])
    cov = np.full((6, 6), 0.00003)
    np.fill_diagonal(cov, [0.00016, 0.00004, 0.000004, 0.00075, 0.00025, 0.00015])
    # Zero out cross-correlation for T-bill proxy SGOV
    cov[2, :] = 0.0
    cov[:, 2] = 0.0
    cov[2, 2] = 0.000004
    rets = rng.multivariate_normal(daily_mu, cov, size=n_days)
    return pd.DataFrame(100.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=cols)


def test_core_engine_has_zero_streamlit_imports() -> None:
    core_root = Path(__file__).resolve().parents[1] / "core"
    for subdir in ("engine", "signals", "ips", "solver", "ledger", "backtest"):
        pkg_dir = core_root / subdir
        assert pkg_dir.is_dir(), f"Expected core/{subdir} directory to exist"
        for py_file in pkg_dir.glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert not alias.name.startswith("streamlit"), (
                            f"Streamlit import in core/{subdir}/{py_file.name}"
                        )
                elif isinstance(node, ast.ImportFrom) and node.module:
                    assert not node.module.startswith("streamlit"), (
                        f"Streamlit import in core/{subdir}/{py_file.name}"
                    )


def test_ledoit_wolf_shrinkage_is_psd_and_bounded() -> None:
    prices = _synthetic_prices()
    daily_rets = prices[["VTI", "BND", "SGOV", "NVDA", "XOM"]].pct_change().dropna()
    shrunk_cov, delta = ledoit_wolf_covariance(daily_rets)

    assert 0.0 <= delta <= 1.0
    eigvals = np.linalg.eigvalsh(shrunk_cov.to_numpy())
    assert np.all(eigvals >= -1e-12)
    assert np.allclose(shrunk_cov.to_numpy(), shrunk_cov.to_numpy().T)


def test_optimize_from_constraint_spec_enforces_exclusions_caps_liquidity_and_vol() -> None:
    prices = _synthetic_prices()
    universe = ["VTI", "BND", "SGOV", "NVDA", "XOM"]
    stats = compute_return_stats(prices[universe], use_ledoit_wolf=True)

    spec = ConstraintSpec(
        tickers=universe,
        default_min_weight=0.0,
        default_max_weight=0.45,
        max_weights={"NVDA": 0.15},
        excluded_tickers=["XOM"],
        min_liquidity_pct=0.25,
        max_volatility=0.14,
        objective="Max Sharpe",
        risk_free_rate=0.04,
    )

    result = optimize_from_constraint_spec(stats, spec)
    w = result.weights

    assert abs(float(w.sum()) - 1.0) < 1e-6
    assert float(w["XOM"]) == pytest.approx(0.0, abs=1e-6)
    assert float(w["NVDA"]) <= 0.15 + 1e-5
    assert float(w["BND"] + w["SGOV"]) >= 0.25 - 1e-4
    # Strictly enforce zero volatility-cap overshoot
    assert result.volatility <= spec.max_volatility + 1e-9

    # Constrained frontier & MC respect spec cleanly
    frontier = compute_efficient_frontier(stats, 0.04, 0.0, 0.45, n_points=25, spec=spec)
    mc = run_monte_carlo(stats, 0.04, 0.0, 0.45, n_portfolios=1000, spec=spec)
    assert not frontier.empty
    assert len(mc) > 0


def test_impossible_volatility_cap_raises_clear_error() -> None:
    prices = _synthetic_prices()
    stats = compute_return_stats(prices[["VTI", "NVDA", "XOM"]], use_ledoit_wolf=True)
    spec = ConstraintSpec(
        tickers=["VTI", "NVDA", "XOM"],
        default_max_weight=0.50,
        max_volatility=0.01,  # Impossible for all-equity basket
    )
    with pytest.raises(OptimizationError, match="volatility cap"):
        optimize_from_constraint_spec(stats, spec)


def test_regime_backtest_returns_macro_and_volatility_regimes() -> None:
    prices = _synthetic_prices()
    stats = compute_return_stats(prices[["VTI", "BND", "SGOV"]], use_ledoit_wolf=True)
    w = pd.Series({"VTI": 0.50, "BND": 0.30, "SGOV": 0.20})
    port_r = compute_portfolio_daily_returns(stats.daily_returns, w)
    spy_r = prices["SPY"].pct_change().dropna()

    metrics = compute_metrics(port_r, spy_r, 0.0425)
    assert metrics.cvar_95 <= metrics.var_95
    regimes = compute_regime_backtest(port_r, spy_r)
    assert len(regimes) >= 2
    assert any("High-Vol SPY" in r.regime_name for r in regimes)
