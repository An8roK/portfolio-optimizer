"""Backwards-compatible re-exports for Plotly charts (delegates to ui.charts)."""

from ui.charts import (
    plot_backtest_growth,
    plot_correlation_heatmap,
    plot_drift_corridors,
    plot_efficient_frontier,
    plot_goal_funding_fan,
    plot_ips_weights,
    plot_sensitivity_sharpe_heatmap,
    plot_sensitivity_weight_heatmap,
    plot_underwater_drawdown,
)

__all__ = [
    "plot_backtest_growth",
    "plot_correlation_heatmap",
    "plot_drift_corridors",
    "plot_efficient_frontier",
    "plot_goal_funding_fan",
    "plot_ips_weights",
    "plot_sensitivity_sharpe_heatmap",
    "plot_sensitivity_weight_heatmap",
    "plot_underwater_drawdown",
]
