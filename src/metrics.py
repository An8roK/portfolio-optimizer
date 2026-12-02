"""Backwards-compatible re-exports for risk metrics (delegates to core.engine.metrics)."""

from core.engine.contracts import RegimeMetrics
from core.engine.metrics import (
    INITIAL_CAPITAL,
    TRADING_DAYS,
    VAR_CONFIDENCE_TAIL,
    PerformanceMetrics,
    build_metrics_comparison_table,
    compute_growth_and_drawdown,
    compute_metrics,
    compute_portfolio_daily_returns,
    compute_regime_backtest,
)

__all__ = [
    "INITIAL_CAPITAL",
    "TRADING_DAYS",
    "VAR_CONFIDENCE_TAIL",
    "PerformanceMetrics",
    "RegimeMetrics",
    "build_metrics_comparison_table",
    "compute_growth_and_drawdown",
    "compute_metrics",
    "compute_portfolio_daily_returns",
    "compute_regime_backtest",
]
