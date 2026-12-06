"""Theme-adaptive institutional Plotly visualizations (crisp in Streamlit dark & light modes)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.engine.contracts import PortfolioResult, SensitivityResult
from core.ips.goals import GoalSimulationResult
from core.ips.intake import RRTTLLUProfile
from core.ips.rebalancer import RebalancePlan
from core.ledger.contracts import ShadowNavMetrics
from core.signals.contracts import (
    CreditIssuerSignal,
    CreditSpreadPoint,
    EtfSignal,
    MacroRegionSignal,
)
from core.signals.funnel import UniverseFunnelResult
from core.solver.contracts import (
    BlackLittermanDiagnostics,
    HorseRaceResult,
    SolverResult,
)

# High-contrast palette engineered to stay vivid on both dark and light Streamlit themes.
PRIMARY = "#3B82F6"
TEAL = "#14B8A6"
AMBER = "#F59E0B"
SLATE = "#94A3B8"
CRIMSON = "#EF4444"
EMERALD = "#22C55E"
GRID_COLOR = "rgba(148, 163, 184, 0.22)"
AXIS_LINE_COLOR = "rgba(148, 163, 184, 0.42)"
FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, Segoe UI, sans-serif"


def _apply_base_layout(
    fig: go.Figure,
    title: str,
    height: int = 470,
    xaxis_title: str | None = None,
    yaxis_title: str | None = None,
) -> go.Figure:
    """Apply transparent, Streamlit-theme-inheriting layout with high contrast in dark & light modes."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=16), x=0.0, xanchor="left"),
        height=height,
        font=dict(family=FONT_FAMILY, size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=60, r=36, t=68, b=56),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
        ),
        xaxis=dict(
            title=xaxis_title,
            showgrid=True,
            gridcolor=GRID_COLOR,
            zeroline=False,
            showline=True,
            linecolor=AXIS_LINE_COLOR,
        ),
        yaxis=dict(
            title=yaxis_title,
            showgrid=True,
            gridcolor=GRID_COLOR,
            zeroline=False,
            showline=True,
            linecolor=AXIS_LINE_COLOR,
        ),
    )
    return fig


def plot_efficient_frontier(
    mc_df: pd.DataFrame,
    frontier_df: pd.DataFrame,
    tangency: PortfolioResult,
    gmv: PortfolioResult,
    equal_weight: PortfolioResult,
    risk_free_rate: float,
    selected_portfolio: PortfolioResult | None = None,
    unconstrained_frontier_df: pd.DataFrame | None = None,
    max_volatility_cap: float | None = None,
    show_full_unconstrained_tail: bool = False,
    active_solver_result: SolverResult | None = None,
) -> go.Figure:
    """Plot Monte Carlo cloud, Efficient Frontier (plus optional IPS overlay), CAL, and markers."""
    fig = go.Figure()

    # Determine decision-region X-axis ceiling when an IPS volatility cap is active.
    focus_x_max: float | None = None
    if max_volatility_cap is not None and not show_full_unconstrained_tail:
        focus_x_max = max(
            max_volatility_cap * 2.2,
            0.22,
            tangency.volatility * 1.18,
            gmv.volatility * 1.18,
        )

    # 1. Monte Carlo cloud colored by Sharpe ratio.
    fig.add_trace(
        go.Scattergl(
            x=mc_df["volatility"],
            y=mc_df["return"],
            mode="markers",
            name="Monte Carlo (5,000)",
            marker=dict(
                size=4.5,
                color=mc_df["sharpe"],
                colorscale="Viridis",
                opacity=0.58,
                showscale=True,
                colorbar=dict(
                    title=dict(text="Sharpe", side="top"),
                    thickness=12,
                    len=0.72,
                    x=1.02,
                ),
            ),
            customdata=mc_df["sharpe"],
            hovertemplate=(
                "Volatility: %{x:.2%}<br>"
                "Expected Return: %{y:.2%}<br>"
                "Sharpe Ratio: %{customdata:.2f}<extra>Monte Carlo</extra>"
            ),
        )
    )

    # Optional unconstrained reference frontier when viewing an IPS-constrained mandate.
    if unconstrained_frontier_df is not None and not unconstrained_frontier_df.empty:
        fig.add_trace(
            go.Scatter(
                x=unconstrained_frontier_df["volatility"],
                y=unconstrained_frontier_df["return"],
                mode="lines",
                name="Unconstrained Frontier",
                line=dict(color=SLATE, width=2.2, dash="dot"),
                customdata=unconstrained_frontier_df["sharpe"],
                hovertemplate=(
                    "Volatility: %{x:.2%}<br>"
                    "Expected Return: %{y:.2%}<br>"
                    "Sharpe: %{customdata:.2f}<extra>Unconstrained Frontier</extra>"
                ),
            )
        )

    # 2. Active Efficient Frontier curve.
    frontier_label = (
        "IPS-Constrained Frontier" if unconstrained_frontier_df is not None else "Efficient Frontier"
    )
    fig.add_trace(
        go.Scatter(
            x=frontier_df["volatility"],
            y=frontier_df["return"],
            mode="lines",
            name=frontier_label,
            line=dict(color=PRIMARY, width=3.4),
            customdata=frontier_df["sharpe"],
            hovertemplate=(
                "Volatility: %{x:.2%}<br>"
                "Expected Return: %{y:.2%}<br>"
                "Sharpe Ratio: %{customdata:.2f}<extra>" + frontier_label + "</extra>"
            ),
        )
    )

    # 3. Capital Allocation Line bounded cleanly to the active horizontal horizon.
    if tangency.volatility > 1e-9:
        full_max_vol = max(
            float(frontier_df["volatility"].max()),
            float(mc_df["volatility"].max()),
            equal_weight.volatility,
            tangency.volatility,
        )
        cal_end_x = focus_x_max if focus_x_max is not None else full_max_vol * 1.06
        cal_x = np.array([0.0, tangency.volatility, max(cal_end_x, tangency.volatility * 1.08)])
        cal_slope = (tangency.expected_return - risk_free_rate) / tangency.volatility
        cal_y = risk_free_rate + cal_slope * cal_x

        fig.add_trace(
            go.Scatter(
                x=cal_x,
                y=cal_y,
                mode="lines",
                name="Capital Allocation Line",
                line=dict(color=AMBER, width=2.0, dash="dash"),
                hovertemplate="Volatility: %{x:.2%}<br>Expected Return: %{y:.2%}<extra>CAL</extra>",
            )
        )

    # Optional IPS Volatility Cap line with crisp high-contrast pill annotation.
    if max_volatility_cap is not None:
        fig.add_vline(
            x=max_volatility_cap,
            line_width=2.0,
            line_dash="dashdot",
            line_color=CRIMSON,
            annotation_text=f"IPS Vol Cap ({max_volatility_cap:.2%})",
            annotation_position="top right",
            annotation_font=dict(size=12, color=CRIMSON),
            annotation_bgcolor="rgba(239, 68, 68, 0.14)",
            annotation_bordercolor=CRIMSON,
            annotation_borderwidth=1,
            annotation_borderpad=4,
        )

    # 4. Key portfolio markers.
    marker_specs = [
        (tangency, "Tangency (Max Sharpe)", "star", 17, AMBER),
        (gmv, "Min Variance (GMV)", "diamond", 13, TEAL),
        (equal_weight, "Equal Weight (1/N)", "square", 11, SLATE),
    ]
    if selected_portfolio is not None and selected_portfolio.name == "Target Return":
        marker_specs.append((selected_portfolio, "Target Return (Active)", "circle", 13, CRIMSON))

    for port, label, symbol, size, color in marker_specs:
        fig.add_trace(
            go.Scatter(
                x=[port.volatility],
                y=[port.expected_return],
                mode="markers",
                name=label,
                marker=dict(
                    symbol=symbol,
                    size=size,
                    color=color,
                    line=dict(color="rgba(15, 23, 42, 0.75)", width=1.4),
                ),
                hovertemplate=(
                    f"<b>{label}</b><br>"
                    "Volatility: %{x:.2%}<br>"
                    "Expected Return: %{y:.2%}<br>"
                    f"Sharpe Ratio: {port.sharpe_ratio:.2f}<extra></extra>"
                ),
            )
        )

    if active_solver_result is not None:
        fig.add_trace(
            go.Scatter(
                x=[active_solver_result.annualized_vol],
                y=[active_solver_result.expected_return],
                mode="markers",
                name=f"Active Solver ({active_solver_result.display_name})",
                marker=dict(
                    symbol="hexagon",
                    size=16,
                    color=EMERALD,
                    line=dict(color="#FFFFFF", width=1.8),
                ),
                hovertemplate=(
                    f"<b>{active_solver_result.display_name}</b><br>"
                    "Volatility: %{x:.2%}<br>"
                    "Expected Return: %{y:.2%}<br>"
                    f"Sharpe Ratio: {active_solver_result.sharpe_ratio:.2f}<br>"
                    f"Effective N: {active_solver_result.effective_n:.1f}<extra></extra>"
                ),
            )
        )

    _apply_base_layout(
        fig,
        title="Efficient Frontier, Monte Carlo Cloud & Capital Allocation Line",
        height=520,
        xaxis_title="Annualized Volatility",
        yaxis_title="Annualized Expected Return",
    )

    if focus_x_max is not None:
        # Scale Y-axis proportionally to points visible inside the IPS decision region.
        visible_y: list[float] = [
            risk_free_rate,
            tangency.expected_return,
            gmv.expected_return,
        ]
        if equal_weight.volatility <= focus_x_max:
            visible_y.append(equal_weight.expected_return)
        if selected_portfolio is not None and selected_portfolio.volatility <= focus_x_max:
            visible_y.append(selected_portfolio.expected_return)

        mc_vis = mc_df.loc[mc_df["volatility"] <= focus_x_max, "return"]
        if not mc_vis.empty:
            visible_y.extend([float(mc_vis.min()), float(mc_vis.max())])

        fr_vis = frontier_df.loc[frontier_df["volatility"] <= focus_x_max, "return"]
        if not fr_vis.empty:
            visible_y.extend([float(fr_vis.min()), float(fr_vis.max())])

        if unconstrained_frontier_df is not None and not unconstrained_frontier_df.empty:
            unc_vis = unconstrained_frontier_df.loc[
                unconstrained_frontier_df["volatility"] <= focus_x_max, "return"
            ]
            if not unc_vis.empty:
                visible_y.extend([float(unc_vis.min()), float(unc_vis.max())])

        y_min = min(visible_y)
        y_max = max(visible_y)
        y_pad = max((y_max - y_min) * 0.14, 0.015)

        fig.update_xaxes(tickformat=".1%", range=[0.0, focus_x_max])
        fig.update_yaxes(tickformat=".1%", range=[y_min - y_pad, y_max + y_pad])
    else:
        fig.update_xaxes(tickformat=".1%", rangemode="tozero")
        fig.update_yaxes(tickformat=".1%")

    fig.update_layout(
        title=dict(y=0.97, yanchor="top"),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
        ),
        margin=dict(l=64, r=84, t=118, b=56),
    )
    return fig


def plot_ips_weights(
    weights: pd.Series,
    min_weight: float,
    max_weight: float,
    title: str = "Optimal IPS Portfolio Weights",
) -> go.Figure:
    """Horizontal bar chart of optimal asset weights with IPS min/max constraint markers."""
    sorted_w = weights.sort_values(ascending=True)

    fig = go.Figure(
        go.Bar(
            x=sorted_w.values,
            y=sorted_w.index,
            orientation="h",
            marker=dict(color=PRIMARY, line=dict(width=0)),
            text=[f"{val:.1%}" for val in sorted_w.values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>Target Weight: %{x:.2%}<extra></extra>",
        )
    )

    if max_weight < 1.0:
        fig.add_vline(
            x=max_weight,
            line_width=1.6,
            line_dash="dash",
            line_color=AMBER,
            annotation_text=f"Default Cap {max_weight:.0%}",
            annotation_position="top right",
            annotation_font=dict(size=11, color=AMBER),
        )
    if min_weight > 0.0:
        fig.add_vline(
            x=min_weight,
            line_width=1.6,
            line_dash="dot",
            line_color=TEAL,
            annotation_text=f"Min {min_weight:.0%}",
            annotation_position="top left",
            annotation_font=dict(size=11, color=TEAL),
        )

    x_upper = max(float(sorted_w.max()) * 1.22, max_weight * 1.12, 0.15)
    _apply_base_layout(
        fig,
        title=title,
        height=420,
        xaxis_title="Allocation Weight",
        yaxis_title=None,
    )
    fig.update_xaxes(tickformat=".0%", range=[0.0, min(x_upper, 1.15)])
    fig.update_layout(showlegend=False, margin=dict(l=60, r=48, t=64, b=52))
    return fig


def plot_correlation_heatmap(corr_matrix: pd.DataFrame) -> go.Figure:
    """Annotated diverging correlation heatmap across the asset basket."""
    show_cell_text = len(corr_matrix) <= 14
    heatmap_kwargs: dict = dict(
        z=corr_matrix.to_numpy(dtype=float),
        x=list(corr_matrix.columns),
        y=list(corr_matrix.index),
        zmin=-1.0,
        zmax=1.0,
        zmid=0.0,
        colorscale="RdBu_r",
        colorbar=dict(title=dict(text="Corr", side="top"), thickness=12, len=0.82),
        hovertemplate="%{y} vs %{x}<br>Correlation: %{z:.3f}<extra></extra>",
    )
    if show_cell_text:
        heatmap_kwargs["text"] = np.round(corr_matrix.to_numpy(dtype=float), 2)
        heatmap_kwargs["texttemplate"] = "%{text:.2f}"
        heatmap_kwargs["textfont"] = dict(size=12)

    fig = go.Figure(go.Heatmap(**heatmap_kwargs))

    _apply_base_layout(
        fig,
        title="Asset Return Correlation Matrix",
        height=420,
        xaxis_title=None,
        yaxis_title=None,
    )
    fig.update_yaxes(autorange="reversed", showgrid=False)
    fig.update_xaxes(showgrid=False)
    fig.update_layout(margin=dict(l=60, r=60, t=64, b=52))
    return fig


def plot_backtest_growth(
    port_growth: pd.Series,
    spy_growth: pd.Series,
    portfolio_label: str = "Optimized Portfolio",
) -> go.Figure:
    """Cumulative growth of $10,000 comparing the active portfolio against SPY."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=port_growth.index,
            y=port_growth.values,
            mode="lines",
            name=portfolio_label,
            line=dict(color=PRIMARY, width=2.8),
            hovertemplate="$%{y:,.0f}<extra>" + portfolio_label + "</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=spy_growth.index,
            y=spy_growth.values,
            mode="lines",
            name="SPY Benchmark",
            line=dict(color=SLATE, width=2.1, dash="dot"),
            hovertemplate="$%{y:,.0f}<extra>SPY Benchmark</extra>",
        )
    )

    _apply_base_layout(
        fig,
        title="Historical Growth of $10,000 (Daily Rebalanced)",
        height=400,
        xaxis_title=None,
        yaxis_title="Portfolio Value (USD)",
    )
    fig.update_yaxes(tickprefix="$", tickformat=",.0f")
    fig.update_layout(hovermode="x unified")
    return fig


def plot_underwater_drawdown(
    port_dd: pd.Series,
    spy_dd: pd.Series,
    portfolio_label: str = "Optimized Portfolio",
) -> go.Figure:
    """Underwater drawdown area curves comparing the active portfolio against SPY."""
    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=port_dd.index,
            y=port_dd.values,
            mode="lines",
            name=portfolio_label,
            line=dict(color=CRIMSON, width=2.1),
            fill="tozeroy",
            fillcolor="rgba(239, 68, 68, 0.18)",
            hovertemplate="%{y:.2%}<extra>" + portfolio_label + "</extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=spy_dd.index,
            y=spy_dd.values,
            mode="lines",
            name="SPY Benchmark",
            line=dict(color=SLATE, width=1.8, dash="dot"),
            fill="tozeroy",
            fillcolor="rgba(148, 163, 184, 0.14)",
            hovertemplate="%{y:.2%}<extra>SPY Benchmark</extra>",
        )
    )

    _apply_base_layout(
        fig,
        title="Underwater Drawdown vs. SPY",
        height=340,
        xaxis_title=None,
        yaxis_title="Drawdown from Peak",
    )
    fig.update_yaxes(tickformat=".0%", zeroline=True, zerolinecolor=AXIS_LINE_COLOR)
    fig.update_layout(hovermode="x unified")
    return fig


def _build_weight_hover_matrix(sensitivity: SensitivityResult) -> list[list[str]]:
    hover_grid: list[list[str]] = []
    for lb_label in sensitivity.lookback_labels:
        row_text: list[str] = []
        for rf in sensitivity.risk_free_rates:
            weights = sensitivity.weights_by_cell[(lb_label, rf)]
            breakdown = "<br>".join(
                f"{ticker}: {w:.1%}" for ticker, w in weights.sort_values(ascending=False).items()
            )
            row_text.append(breakdown)
        hover_grid.append(row_text)
    return hover_grid


def plot_sensitivity_sharpe_heatmap(sensitivity: SensitivityResult) -> go.Figure:
    """Heatmap of optimal Max Sharpe ratio across lookback windows and risk-free rates."""
    z_vals = sensitivity.sharpe_matrix.to_numpy(dtype=float)
    hover_weights = _build_weight_hover_matrix(sensitivity)

    fig = go.Figure(
        go.Heatmap(
            z=z_vals,
            x=list(sensitivity.sharpe_matrix.columns),
            y=list(sensitivity.sharpe_matrix.index),
            colorscale="YlGnBu",
            text=np.round(z_vals, 2),
            texttemplate="%{text:.2f}",
            textfont=dict(size=12),
            customdata=hover_weights,
            colorbar=dict(title=dict(text="Sharpe", side="top"), thickness=12, len=0.85),
            hovertemplate=(
                "<b>Lookback: %{y} | Risk-Free: %{x}</b><br>"
                "Optimal Sharpe: %{z:.2f}<br><br>"
                "<b>Optimal Weights:</b><br>%{customdata}<extra></extra>"
            ),
        )
    )

    _apply_base_layout(
        fig,
        title="Optimal Max Sharpe Ratio Sensitivity (Lookback × Risk-Free Rate)",
        height=390,
        xaxis_title="Risk-Free Rate Assumption",
        yaxis_title="Historical Lookback Window",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    fig.update_layout(margin=dict(l=84, r=64, t=64, b=56))
    return fig


def plot_sensitivity_weight_heatmap(
    sensitivity: SensitivityResult,
    ticker: str,
) -> go.Figure:
    """Heatmap of a selected asset's optimal Max-Sharpe weight across lookback and rf assumptions."""
    z_rows: list[list[float]] = []
    for lb_label in sensitivity.lookback_labels:
        z_rows.append(
            [
                float(sensitivity.weights_by_cell[(lb_label, rf)].get(ticker, 0.0))
                for rf in sensitivity.risk_free_rates
            ]
        )
    z_vals = np.array(z_rows, dtype=float)
    hover_weights = _build_weight_hover_matrix(sensitivity)

    fig = go.Figure(
        go.Heatmap(
            z=z_vals,
            x=list(sensitivity.sharpe_matrix.columns),
            y=list(sensitivity.sharpe_matrix.index),
            zmin=0.0,
            zmax=max(float(z_vals.max()), 0.05),
            colorscale="Blues",
            text=z_vals,
            texttemplate="%{text:.1%}",
            textfont=dict(size=12),
            customdata=hover_weights,
            colorbar=dict(
                title=dict(text="Weight", side="top"),
                tickformat=".0%",
                thickness=12,
                len=0.85,
            ),
            hovertemplate=(
                f"<b>{ticker} Weight — Lookback: %{{y}} | Rf: %{{x}}</b><br>"
                "Optimal Weight: %{z:.1%}<br><br>"
                "<b>Full Portfolio:</b><br>%{customdata}<extra></extra>"
            ),
        )
    )

    _apply_base_layout(
        fig,
        title=f"Optimal Weight Sensitivity for {ticker} (Lookback × Risk-Free Rate)",
        height=390,
        xaxis_title="Risk-Free Rate Assumption",
        yaxis_title="Historical Lookback Window",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False)
    fig.update_layout(margin=dict(l=84, r=64, t=64, b=56))
    return fig


def plot_goal_funding_fan(
    sim: GoalSimulationResult,
    target_terminal_wealth: float = 0.0,
) -> go.Figure:
    """Multi-year wealth projection fan chart (P10–P90, P25–P75, Median P50)."""
    fig = go.Figure()
    x = sim.years

    fig.add_trace(
        go.Scatter(
            x=np.concatenate([x, x[::-1]]),
            y=np.concatenate([sim.percentiles["p90"], sim.percentiles["p10"][::-1]]),
            fill="toself",
            fillcolor="rgba(20, 184, 166, 0.14)",
            line=dict(color="rgba(255,255,255,0)"),
            name="10th–90th Percentile",
            hoverinfo="skip",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=np.concatenate([x, x[::-1]]),
            y=np.concatenate([sim.percentiles["p75"], sim.percentiles["p25"][::-1]]),
            fill="toself",
            fillcolor="rgba(59, 130, 246, 0.24)",
            line=dict(color="rgba(255,255,255,0)"),
            name="25th–75th Percentile",
            hoverinfo="skip",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=x,
            y=sim.percentiles["p50"],
            mode="lines",
            name="Median (P50)",
            line=dict(color=PRIMARY, width=3.2),
            hovertemplate="Year %{x}<br>Median Wealth: $%{y:,.0f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=sim.percentiles["p10"],
            mode="lines",
            name="Downside Stress (P10)",
            line=dict(color=CRIMSON, width=2.0, dash="dot"),
            hovertemplate="Year %{x}<br>P10 Stress Wealth: $%{y:,.0f}<extra></extra>",
        )
    )

    if target_terminal_wealth > 0:
        fig.add_hline(
            y=target_terminal_wealth,
            line_width=1.8,
            line_dash="dash",
            line_color=AMBER,
            annotation_text=f"Target Terminal Wealth (${target_terminal_wealth:,.0f})",
            annotation_position="top left",
            annotation_font=dict(size=11, color=AMBER),
        )

    _apply_base_layout(
        fig,
        title="Goal-Funding Monte Carlo Wealth Projection (Sequence-of-Returns Risk)",
        height=430,
        xaxis_title="Projection Year",
        yaxis_title="Projected Portfolio Value (USD)",
    )
    fig.update_yaxes(tickprefix="$", tickformat=",.0f", rangemode="tozero")
    fig.update_layout(hovermode="x unified")
    return fig


def plot_drift_corridors(plan: RebalancePlan) -> go.Figure:
    """Visualize actual vs. target portfolio weights against IPS rebalancing corridors."""
    orders = list(reversed(plan.orders))
    tickers = [o.ticker for o in orders]
    targets = [o.target_weight for o in orders]
    currents = [o.current_weight for o in orders]
    lows = [o.min_band for o in orders]
    highs = [o.max_band for o in orders]
    colors = [CRIMSON if o.breached_band else EMERALD for o in orders]

    fig = go.Figure()

    fig.add_trace(
        go.Bar(
            y=tickers,
            x=[hi - lo for lo, hi in zip(lows, highs)],
            base=lows,
            orientation="h",
            name="IPS Corridor [Min, Max]",
            marker=dict(
                color="rgba(59, 130, 246, 0.20)",
                line=dict(color="rgba(59, 130, 246, 0.55)", width=1.2),
            ),
            hovertemplate="<b>%{y}</b><br>Corridor Width: %{x:.1%}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=targets,
            y=tickers,
            mode="markers",
            name="IPS Target",
            marker=dict(symbol="line-ns-open", size=18, color=PRIMARY, line=dict(width=3, color=PRIMARY)),
            hovertemplate="<b>%{y}</b><br>Target Weight: %{x:.2%}<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=currents,
            y=tickers,
            mode="markers",
            name="Current Holding",
            marker=dict(size=12, color=colors, line=dict(color="rgba(15, 23, 42, 0.75)", width=1.4)),
            customdata=[o.drift_pct for o in orders],
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Current Weight: %{x:.2%}<br>"
                "Drift vs Target: %{customdata:+.2%}<extra></extra>"
            ),
        )
    )

    max_x = max([*highs, *currents, 0.25]) * 1.15
    _apply_base_layout(
        fig,
        title="Holdings Drift vs. IPS Rebalancing Corridors",
        height=max(340, 44 * len(tickers) + 120),
        xaxis_title="Portfolio Weight",
        yaxis_title=None,
    )
    fig.update_xaxes(tickformat=".0%", range=[0.0, min(max_x, 1.05)])
    return fig


# ---------------------------------------------------------------------------
# Phase 1 Glass-Box IPS Funnel, Risk Glidepath & 4-Spoke Signal Bus Charts
# ---------------------------------------------------------------------------

VIOLET = "#8B5CF6"
CYAN = "#06B6D4"
ROSE = "#F43F5E"


def plot_universe_funnel(funnel: UniverseFunnelResult) -> go.Figure:
    """Horizontal subtractive universe funnel narrowing 220 bus assets to Core + Satellite."""
    labels = [s.stage_name for s in funnel.stages]
    values = [s.total_count for s in funnel.stages]
    texts = [
        f"<b>{s.total_count}  ({s.etf_count} ETFs · {s.equity_count} Eq)</b>"
        for s in funnel.stages
    ]
    custom = [
        [s.etf_count, s.equity_count, s.dropped_count, s.description]
        for s in funnel.stages
    ]
    colors = ["#475569", "#2563EB", "#0891B2", "#D97706", "#16A34A"]

    fig = go.Figure(
        go.Funnel(
            y=labels,
            x=values,
            text=texts,
            textposition="inside",
            textinfo="text",
            textfont=dict(color="#FFFFFF", size=12, family=FONT_FAMILY),
            insidetextfont=dict(color="#FFFFFF", size=12, family=FONT_FAMILY),
            marker=dict(color=colors[: len(labels)], line=dict(width=1.2, color="rgba(15,23,42,0.45)")),
            connector=dict(line=dict(color="rgba(148,163,184,0.30)", width=1.5, dash="dot")),
            customdata=custom,
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Surviving Assets: <b>%{x}</b> (%{customdata[0]} ETFs + %{customdata[1]} Equities)<br>"
                "Dropped at Gate: %{customdata[2]}<br>"
                "Gate Rule: %{customdata[3]}<extra></extra>"
            ),
        )
    )
    _apply_base_layout(
        fig,
        title="Subtractive Universe Funnel (220 Bus Assets → Active Portfolio Universe)",
        height=390,
        xaxis_title=None,
        yaxis_title=None,
    )
    fig.update_layout(showlegend=False, margin=dict(l=175, r=28, t=58, b=36))
    fig.update_yaxes(showgrid=False)
    fig.update_xaxes(showgrid=False, showticklabels=False, showline=False)
    return fig


def plot_risk_glidepath(glidepath_df: pd.DataFrame, profile: RRTTLLUProfile) -> go.Figure:
    """Horizon risk glidepath showing Max Equity %, Min Defensive %, and Volatility Ceiling %."""
    fig = go.Figure()
    x = glidepath_df["year"]

    fig.add_trace(
        go.Scatter(
            x=x,
            y=glidepath_df["max_equity_pct"],
            mode="lines",
            name="Max Equity Ceiling (%)",
            line=dict(color=PRIMARY, width=2.8),
            fill="tozeroy",
            fillcolor="rgba(59, 130, 246, 0.16)",
            hovertemplate="Year %{x}<br>Max Equity: %{y:.1f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=glidepath_df["min_defensive_pct"],
            mode="lines",
            name="Min Defensive / Fixed Income (%)",
            line=dict(color=TEAL, width=2.2, dash="dot"),
            hovertemplate="Year %{x}<br>Min Defensive: %{y:.1f}%<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=glidepath_df["max_volatility_pct"],
            mode="lines+markers",
            name="Max Annualized Volatility (%)",
            line=dict(color=AMBER, width=2.6, dash="dash"),
            marker=dict(size=4.5, color=AMBER),
            hovertemplate="Year %{x}<br>Max Volatility Cap: %{y:.1f}%<extra></extra>",
        )
    )

    mode_label = (
        "Perpetual Steady-State Risk Budget"
        if profile.horizon_type == "PERPETUAL"
        else (
            f"Finite {profile.horizon_years}Y Glidepath (De-Risking Active)"
            if profile.glidepath_enabled
            else f"Finite {profile.horizon_years}Y Flat Ceiling (Glidepath Off)"
        )
    )
    _apply_base_layout(
        fig,
        title=f"Risk Glidepath & Sleeve Ceiling — {mode_label}",
        height=410,
        xaxis_title="Years Elapsed in Mandate",
        yaxis_title="Allocation / Volatility Ceiling (%)",
    )
    fig.update_yaxes(ticksuffix="%", range=[0, 105])
    fig.update_layout(
        hovermode="x unified",
        title=dict(y=0.96, yanchor="top"),
        margin=dict(l=58, r=28, t=75, b=78),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
        ),
    )
    return fig


def _assign_collision_free_textpositions(
    points: list[tuple[str, float, float]],
    proximity_threshold: float = 0.14,
) -> dict[str, str]:
    """Deterministically assign Plotly textposition per label to prevent overlapping markers."""
    if not points:
        return {}
    xs = np.array([p[1] for p in points], dtype=float)
    ys = np.array([p[2] for p in points], dtype=float)
    x_span = max(float(xs.max() - xs.min()), 1e-6)
    y_span = max(float(ys.max() - ys.min()), 1e-6)
    norm_coords = {
        code: ((x - float(xs.min())) / x_span, (y - float(ys.min())) / y_span)
        for code, x, y in points
    }

    # Candidate positions with approximate unit offset vectors in normalized plot space.
    candidates: tuple[tuple[str, float, float], ...] = (
        ("top center", 0.0, 1.0),
        ("bottom center", 0.0, -1.0),
        ("middle right", 1.0, 0.0),
        ("middle left", -1.0, 0.0),
        ("top right", 0.75, 0.75),
        ("bottom left", -0.75, -0.75),
        ("top left", -0.75, 0.75),
        ("bottom right", 0.75, -0.75),
    )

    assigned: dict[str, str] = {}
    ordered_codes = sorted(norm_coords.keys(), key=lambda c: (norm_coords[c][1], norm_coords[c][0], c))

    for code in ordered_codes:
        cx, cy = norm_coords[code]
        neighbors = [
            other
            for other in ordered_codes
            if other != code
            and np.hypot(cx - norm_coords[other][0], cy - norm_coords[other][1]) <= proximity_threshold
        ]
        if not neighbors:
            assigned[code] = "top center"
            continue

        used_by_neighbors = {assigned[n] for n in neighbors if n in assigned}
        # Score each candidate by clearance from nearby points and avoid repeating a neighbor's slot.
        best_pos = "top center"
        best_score = -1e9
        label_r = 0.06
        for pos_name, dx, dy in candidates:
            lx = cx + dx * label_r
            ly = cy + dy * label_r
            min_dist = min(
                float(np.hypot(lx - norm_coords[n][0], ly - norm_coords[n][1]))
                for n in neighbors
            )
            penalty = -0.08 if pos_name in used_by_neighbors else 0.0
            score = min_dist + penalty
            if score > best_score:
                best_score = score
                best_pos = pos_name
        assigned[code] = best_pos

    return assigned


def plot_macro_quadrant(
    regions: list[MacroRegionSignal],
    active_region_codes: set[str],
) -> go.Figure:
    """13-Region Global Macro Cycle Quadrant: Cycle Momentum vs. 12M Recession Probability."""
    fig = go.Figure()
    if not regions:
        return _apply_base_layout(fig, title="Global Macro Weather — No Data Available", height=430)

    phase_colors = {
        "Mid Expansion": EMERALD,
        "Early Upswing": TEAL,
        "Initial Recovery": CYAN,
        "Late Upswing / Peak": PRIMARY,
        "Early Slowdown": AMBER,
        "Late Slowdown / Stagnation": "#F97316",
        "Accelerating Contraction": CRIMSON,
        "Deep Contraction / Trough": ROSE,
    }

    # Compute collision-aware label slots across ALL regions so nearby points (e.g. IND & GLOBAL_SYNC) never collide.
    pos_map = _assign_collision_free_textpositions(
        [(r.region_code, float(r.cycle_velocity), float(r.rec_prob_12m)) for r in regions]
    )

    # Quadrant guide lines
    fig.add_vline(x=0.0, line_width=1.2, line_dash="dash", line_color=AXIS_LINE_COLOR)
    fig.add_hline(y=0.25, line_width=1.2, line_dash="dash", line_color=AXIS_LINE_COLOR)

    for in_mandate, group_label in ((True, "Active in Client Mandate"), (False, "Outside Mandate Scope")):
        subset = [
            r for r in regions
            if (r.region_code in active_region_codes) == in_mandate
        ]
        if not subset:
            continue
        fig.add_trace(
            go.Scatter(
                x=[r.cycle_velocity for r in subset],
                y=[r.rec_prob_12m for r in subset],
                mode="markers+text",
                name=group_label,
                text=[r.region_code for r in subset],
                textposition=[pos_map.get(r.region_code, "top center") for r in subset],
                textfont=dict(size=11 if in_mandate else 10),
                marker=dict(
                    size=[18 if in_mandate else 11 for _ in subset],
                    color=[phase_colors.get(r.phase_label, SLATE) for r in subset],
                    opacity=0.95 if in_mandate else 0.42,
                    line=dict(
                        width=2.2 if in_mandate else 1.0,
                        color="#FFFFFF" if in_mandate else "rgba(148,163,184,0.5)",
                    ),
                ),
                customdata=[
                    [
                        r.region_name,
                        r.phase_label,
                        r.cycle_level,
                        r.inflation_z,
                        r.benchmark_etf,
                        r.as_of_date.isoformat(),
                    ]
                    for r in subset
                ],
                hovertemplate=(
                    "<b>%{customdata[0]} (%{text})</b><br>"
                    "Phase: <b>%{customdata[1]}</b><br>"
                    "Cycle Momentum (Velocity): %{x:+.3f}<br>"
                    "Cycle Level: %{customdata[2]:+.2f}<br>"
                    "12M Recession Prob: %{y:.1%}<br>"
                    "Inflation Z: %{customdata[3]:+.2f}<br>"
                    "Benchmark ETF: %{customdata[4]} | As of %{customdata[5]}<extra></extra>"
                ),
            )
        )

    _apply_base_layout(
        fig,
        title="Global Macro Weather — 13-Region Cycle Quadrant (Momentum vs. 12M Recession Risk)",
        height=460,
        xaxis_title="Cycle Momentum (Kalman Velocity — Positive = Accelerating)",
        yaxis_title="12-Month Recession Probability",
    )
    fig.update_yaxes(tickformat=".0%", range=[-0.04, 1.04])
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        margin=dict(l=62, r=32, t=82, b=54),
    )
    return fig


def plot_macro_forecast_trajectory(
    regions: list[MacroRegionSignal],
    selected_codes: list[str],
) -> go.Figure:
    """18-Month forward Kalman cycle level trajectory with confidence bands."""
    fig = go.Figure()
    palette = [PRIMARY, TEAL, AMBER, VIOLET, ROSE, EMERALD]
    by_code = {r.region_code: r for r in regions}

    fig.add_hline(
        y=0.0,
        line_width=1.3,
        line_dash="dash",
        line_color=AXIS_LINE_COLOR,
        annotation_text="Neutral Trend (0.0)",
        annotation_position="bottom right",
    )

    for idx, code in enumerate(selected_codes):
        reg = by_code.get(code)
        if reg is None or not reg.forecast_path:
            continue
        color = palette[idx % len(palette)]
        pts = sorted(reg.forecast_path, key=lambda p: p.horizon_months)
        dates = [p.target_date.isoformat() for p in pts]
        preds = [p.cycle_level_pred for p in pts]
        lo = [p.level_ci_low for p in pts]
        hi = [p.level_ci_high for p in pts]
        phases = [p.phase_label_pred for p in pts]

        # Only shade CI band for the primary selected region to keep multi-region view clean.
        if idx == 0:
            fig.add_trace(
                go.Scatter(
                    x=[*dates, *dates[::-1]],
                    y=[*hi, *lo[::-1]],
                    fill="toself",
                    fillcolor="rgba(59, 130, 246, 0.14)",
                    line=dict(color="rgba(255,255,255,0)"),
                    name=f"{code} Confidence Band",
                    hoverinfo="skip",
                )
            )

        fig.add_trace(
            go.Scatter(
                x=dates,
                y=preds,
                mode="lines+markers",
                name=f"{code} ({reg.region_name})",
                line=dict(color=color, width=2.8 if idx == 0 else 2.1),
                marker=dict(size=5),
                customdata=phases,
                hovertemplate=(
                    f"<b>{code}</b> (%{{x}})<br>"
                    "Predicted Cycle Level: %{y:+.2f}<br>"
                    "Forecast Phase: %{customdata}<extra></extra>"
                ),
            )
        )

    _apply_base_layout(
        fig,
        title="18-Month Forward Kalman Cycle Trajectory",
        height=410,
        xaxis_title="Forecast Target Month",
        yaxis_title="Predicted Cycle Level (Std. Deviations)",
    )
    fig.update_layout(
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        margin=dict(l=60, r=28, t=80, b=52),
    )
    return fig


def plot_equity_alpha_vs_credit(
    funnel: UniverseFunnelResult,
    credit_veto_tier: str,
    market_filter: str = "All",
    sector_filter: str = "All",
) -> go.Figure:
    """Equity Alpha vs. Value-Trap Matrix (Spokes 2 x 3 joined) with IPS veto lines."""
    fig = go.Figure()
    eq_rows = [r for r in funnel.audit_rows if r.asset_type == "EQUITY"]
    if market_filter != "All":
        eq_rows = [r for r in eq_rows if r.market_label == market_filter]
    if sector_filter != "All":
        eq_rows = [r for r in eq_rows if r.sector_or_sleeve == sector_filter]

    # Reference PD guide line illustrating active credit distress veto threshold.
    veto_guides = {"WATCH": 0.005, "ELEVATED": 0.02, "DISTRESSED": 0.05}
    if credit_veto_tier in veto_guides:
        y_cut = veto_guides[credit_veto_tier]
        fig.add_hline(
            y=y_cut,
            line_width=1.8,
            line_dash="dashdot",
            line_color=CRIMSON,
            annotation_text=f"IPS Credit Veto: {credit_veto_tier} (PD ≥ {y_cut:.1%})",
            annotation_position="top right",
            annotation_font=dict(size=11, color=CRIMSON),
        )

    fig.add_vline(x=0.0, line_width=1.1, line_dash="dot", line_color=AXIS_LINE_COLOR)

    series_specs = [
        ("SELECTED_SATELLITE", "Selected Satellite", EMERALD, "star", 13, 0.96),
        ("ELIGIBLE_BENCH", "Eligible Bench", PRIMARY, "circle", 8, 0.72),
        ("FILTERED_OUT", "Vetoed / Filtered Out by IPS", CRIMSON, "x", 9, 0.65),
    ]

    for status_key, label, color, symbol, size, opacity in series_specs:
        sub = [
            r
            for r in eq_rows
            if r.status == status_key and r.composite_alpha_z is not None
        ]
        if not sub:
            continue
        # Plot UNSCORED issuers slightly above zero if pd_12m is None so they remain visible on radar.
        y_vals = [r.pd_12m if r.pd_12m is not None else 0.0 for r in sub]
        fig.add_trace(
            go.Scatter(
                x=[r.composite_alpha_z for r in sub],
                y=y_vals,
                mode="markers+text" if status_key == "SELECTED_SATELLITE" else "markers",
                text=[r.ticker for r in sub] if status_key == "SELECTED_SATELLITE" else None,
                textposition="top center",
                textfont=dict(size=10),
                name=f"{label} ({len(sub)})",
                marker=dict(
                    symbol=symbol,
                    size=size,
                    color=color,
                    opacity=opacity,
                    line=dict(width=1.0, color="rgba(15,23,42,0.55)"),
                ),
                customdata=[
                    [
                        r.ticker,
                        r.name,
                        r.market_label,
                        r.sector_or_sleeve,
                        r.distress_tier or "UNSCORED",
                        f"{r.factor_coverage_pct:.0f}%" if r.factor_coverage_pct is not None else "N/A",
                        r.reason,
                    ]
                    for r in sub
                ],
                hovertemplate=(
                    "<b>%{customdata[0]}</b> — %{customdata[1]}<br>"
                    "Market: %{customdata[2]} | Sector: %{customdata[3]}<br>"
                    "Composite Alpha Z: <b>%{x:+.2f}</b><br>"
                    "12M PD: <b>%{y:.2%}</b> (Tier: %{customdata[4]})<br>"
                    "Factor Coverage: %{customdata[5]}<br>"
                    "IPS Decision: %{customdata[6]}<extra></extra>"
                ),
            )
        )

    _apply_base_layout(
        fig,
        title="Equity Alpha vs. Credit Value-Trap Matrix (Spokes 2 × 3 Joined)",
        height=490,
        xaxis_title="Composite Fundamental Alpha Z-Score (Value + Quality + FCF Integrity)",
        yaxis_title="12-Month Default Probability (PD 12M)",
    )
    fig.update_yaxes(tickformat=".2%", rangemode="tozero")
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        margin=dict(l=64, r=30, t=82, b=54),
    )
    return fig


def plot_credit_spreads(
    spreads: list[CreditSpreadPoint],
    mode: str = "3Y_OAS",
) -> go.Figure:
    """Daily US Credit Spreads (3Y ICE BofA OAS or 1986-2026 Moody's BAA10Y) with regime shading."""
    fig = go.Figure()
    if not spreads:
        return _apply_base_layout(fig, title="US Credit Spreads — No Data Available", height=420)

    df = pd.DataFrame([s.model_dump() for s in spreads])
    df["trade_date"] = pd.to_datetime(df["trade_date"])
    df = df.sort_values("trade_date")

    if mode == "3Y_OAS":
        sub = df.dropna(subset=["hy_oas_bps"]).copy()
        if not sub.empty:
            cutoff = sub["trade_date"].max() - pd.DateOffset(years=3)
            sub = sub.loc[sub["trade_date"] >= cutoff]
        series = [
            ("hy_oas_bps", "ICE BofA HY OAS (bps)", CRIMSON, 2.5),
            ("ig_oas_bps", "ICE BofA IG OAS (bps)", PRIMARY, 2.2),
            ("bbb_oas_bps", "ICE BofA BBB OAS (bps)", AMBER, 1.8),
        ]
        title = "US Corporate Credit Spreads — Trailing 3Y ICE BofA OAS (bps)"
    else:
        sub = df.dropna(subset=["moodys_baa_10y_bps"]).copy()
        series = [
            ("moodys_baa_10y_bps", "Moody's BAA – 10Y Treasury (bps)", PRIMARY, 2.2),
            ("moodys_aaa_10y_bps", "Moody's AAA – 10Y Treasury (bps)", TEAL, 1.9),
        ]
        title = "Long-History US Credit Spreads — Moody's BAA10Y & AAA10Y (1986–Present)"

    if sub.empty:
        return _apply_base_layout(fig, title=title, height=420)

    # Shade contiguous WIDENING / STRESSED regime intervals (limit vrects for crisp performance).
    regime_series = sub["spread_regime"].fillna("NEUTRAL").to_numpy()
    dates_arr = sub["trade_date"].to_numpy()
    spans: list[tuple[pd.Timestamp, pd.Timestamp, str]] = []
    start_idx: int | None = None
    active_reg: str | None = None
    for i, reg in enumerate(regime_series):
        if reg in {"WIDENING", "STRESSED"}:
            if active_reg != reg:
                if start_idx is not None and active_reg is not None:
                    spans.append((pd.Timestamp(dates_arr[start_idx]), pd.Timestamp(dates_arr[i - 1]), active_reg))
                start_idx = i
                active_reg = reg
        else:
            if start_idx is not None and active_reg is not None:
                spans.append((pd.Timestamp(dates_arr[start_idx]), pd.Timestamp(dates_arr[i - 1]), active_reg))
                start_idx = None
                active_reg = None
    if start_idx is not None and active_reg is not None:
        spans.append((pd.Timestamp(dates_arr[start_idx]), pd.Timestamp(dates_arr[-1]), active_reg))

    # Keep the most recent/significant spans so Plotly renders smoothly even over 40Y history.
    for x0, x1, reg in spans[-45:]:
        fig.add_vrect(
            x0=x0,
            x1=x1,
            fillcolor="rgba(239, 68, 68, 0.16)" if reg == "STRESSED" else "rgba(245, 158, 11, 0.14)",
            line_width=0,
            layer="below",
        )

    for col, label, color, width in series:
        if col in sub.columns and sub[col].notna().any():
            fig.add_trace(
                go.Scatter(
                    x=sub["trade_date"],
                    y=sub[col],
                    mode="lines",
                    name=label,
                    line=dict(color=color, width=width),
                    hovertemplate="%{y:,.0f} bps<extra>" + label + "</extra>",
                )
            )

    _apply_base_layout(
        fig,
        title=title,
        height=420,
        xaxis_title=None,
        yaxis_title="Spread (Basis Points)",
    )
    fig.update_layout(
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        margin=dict(l=60, r=28, t=80, b=46),
    )
    return fig


def plot_issuer_distress_radar(
    issuers: list[CreditIssuerSignal],
    funnel_statuses: dict[str, str],
) -> go.Figure:
    """Bottom-up issuer credit radar: Distance-to-Default vs. 12M PD colored by distress tier."""
    fig = go.Figure()
    scored = [c for c in issuers if c.distance_to_default is not None and c.pd_12m is not None]
    if not scored:
        return _apply_base_layout(fig, title="Bottom-Up Issuer Distress Radar — No Scored Issuers", height=420)

    tier_styles = [
        ("DISTRESSED", CRIMSON, 13),
        ("ELEVATED", "#F97316", 12),
        ("WATCH", AMBER, 11),
        ("LOW", TEAL, 8),
    ]

    for tier_name, color, size in tier_styles:
        sub = [c for c in scored if c.distress_tier == tier_name]
        if not sub:
            continue
        fig.add_trace(
            go.Scatter(
                x=[c.distance_to_default for c in sub],
                y=[c.pd_12m for c in sub],
                mode="markers+text" if tier_name != "LOW" else "markers",
                text=[c.ticker for c in sub] if tier_name != "LOW" else None,
                textposition="top right",
                textfont=dict(size=10),
                name=f"{tier_name} ({len(sub)})",
                marker=dict(
                    size=[
                        size + 3 if funnel_statuses.get(c.ticker) == "SELECTED_SATELLITE" else size
                        for c in sub
                    ],
                    color=color,
                    opacity=0.88 if tier_name != "LOW" else 0.62,
                    line=dict(
                        width=[2.0 if funnel_statuses.get(c.ticker) == "SELECTED_SATELLITE" else 0.8 for c in sub],
                        color="#FFFFFF",
                    ),
                ),
                customdata=[
                    [
                        c.ticker,
                        c.company_name,
                        c.market,
                        c.shadow_rating or "—",
                        funnel_statuses.get(c.ticker, "UNMAPPED"),
                    ]
                    for c in sub
                ],
                hovertemplate=(
                    "<b>%{customdata[0]}</b> — %{customdata[1]} (%{customdata[2]})<br>"
                    "Distance-to-Default: <b>%{x:.2f}σ</b><br>"
                    "12M PD: <b>%{y:.2%}</b><br>"
                    "Shadow Rating: %{customdata[3]} | IPS: %{customdata[4]}<extra></extra>"
                ),
            )
        )

    _apply_base_layout(
        fig,
        title="Bottom-Up Issuer Distress Radar (Distance-to-Default vs. 12M PD)",
        height=420,
        xaxis_title="Merton Distance-to-Default (Lower = Higher Solvency Stress)",
        yaxis_title="Blended 12M Probability of Default",
    )
    fig.update_yaxes(tickformat=".2%", rangemode="tozero")
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        margin=dict(l=64, r=28, t=80, b=52),
    )
    return fig


def plot_etf_risk_return_duration(
    etfs: list[EtfSignal],
    funnel_statuses: dict[str, str],
) -> go.Figure:
    """Core ETF Risk vs. Return vs. Duration (10Y Rate Beta) scatter badged by IPS eligibility."""
    fig = go.Figure()
    valid = [e for e in etfs if e.vol_252d is not None and e.return_1y is not None]
    if not valid:
        return _apply_base_layout(fig, title="Core ETF Building Blocks — No Data Available", height=450)

    for is_core, label, color in (
        (True, "IN MANDATE (Core ETF)", PRIMARY),
        (False, "FILTERED OUT by IPS", SLATE),
    ):
        sub = [e for e in valid if (funnel_statuses.get(e.ticker) == "CORE") == is_core]
        if not sub:
            continue
        sizes = [
            min(max(11.0 + abs(e.rate_beta_10y or 0.0) * 1.6, 11.0), 30.0)
            for e in sub
        ]
        fig.add_trace(
            go.Scatter(
                x=[e.vol_252d for e in sub],
                y=[e.return_1y for e in sub],
                mode="markers+text",
                text=[e.ticker for e in sub],
                textposition="top center",
                textfont=dict(size=10 if is_core else 9),
                name=f"{label} ({len(sub)})",
                marker=dict(
                    size=sizes,
                    color=color,
                    opacity=0.90 if is_core else 0.42,
                    line=dict(width=1.4, color="rgba(15,23,42,0.75)"),
                ),
                customdata=[
                    [
                        e.name,
                        e.ips_asset_class,
                        e.region_code,
                        e.rate_beta_10y if e.rate_beta_10y is not None else 0.0,
                        e.sharpe_1y if e.sharpe_1y is not None else 0.0,
                        e.expense_ratio if e.expense_ratio is not None else 0.0,
                    ]
                    for e in sub
                ],
                hovertemplate=(
                    "<b>%{text}</b> — %{customdata[0]}<br>"
                    "IPS Class: %{customdata[1]} | Region: %{customdata[2]}<br>"
                    "1Y Return: <b>%{y:+.2%}</b> | 252D Vol: <b>%{x:.2%}</b><br>"
                    "10Y Rate Beta (Duration Proxy): %{customdata[3]:+.2f}<br>"
                    "1Y Sharpe: %{customdata[4]:.2f} | Expense Ratio: %{customdata[5]:.2%}<extra></extra>"
                ),
            )
        )

    _apply_base_layout(
        fig,
        title="Core ETF Building Blocks — 1Y Return vs. Volatility (Bubble Size = |10Y Rate Beta|)",
        height=470,
        xaxis_title="252-Day Realized Volatility",
        yaxis_title="Trailing 1-Year Total Return",
    )
    fig.update_xaxes(tickformat=".0%", rangemode="tozero")
    fig.update_yaxes(tickformat=".0%")
    fig.update_layout(
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
        margin=dict(l=62, r=30, t=82, b=52),
    )
    return fig


# ---------------------------------------------------------------------------
# Phase 2 Glass-Box Signal-to-View Bridge & Multi-Solver Horse Race Charts
# ---------------------------------------------------------------------------


def plot_bl_prior_vs_posterior(diag: BlackLittermanDiagnostics) -> go.Figure:
    """Dumbbell comparison of Reverse MVO Equilibrium Returns (Pi) vs. BL Posterior (mu_BL)."""
    fig = go.Figure()
    tickers = list(diag.implied_returns_pi.keys())
    if not tickers:
        return _apply_base_layout(fig, title="Reverse MVO Prior vs. BL Posterior Returns", height=400)

    # Order by largest absolute tilt first so signal-moved assets stand out cleanly.
    ordered = sorted(
        tickers,
        key=lambda t: (abs(diag.return_deltas.get(t, 0.0)), diag.posterior_returns_mu.get(t, 0.0)),
        reverse=True,
    )[:18]
    ordered = list(reversed(ordered))

    pis = [diag.implied_returns_pi[t] for t in ordered]
    posts = [diag.posterior_returns_mu[t] for t in ordered]
    deltas = [diag.return_deltas.get(t, 0.0) for t in ordered]

    # Connector lines illustrating exact shift from Pi -> mu_BL.
    for t, pi_v, post_v, d_v in zip(ordered, pis, posts, deltas):
        line_col = EMERALD if d_v > 1e-5 else (CRIMSON if d_v < -1e-5 else SLATE)
        fig.add_trace(
            go.Scatter(
                x=[pi_v, post_v],
                y=[t, t],
                mode="lines",
                line=dict(color=line_col, width=3.0),
                showlegend=False,
                hoverinfo="skip",
            )
        )

    fig.add_trace(
        go.Scatter(
            x=pis,
            y=ordered,
            mode="markers",
            name="Reverse MVO Prior (Π)",
            marker=dict(size=10, color=SLATE, symbol="circle", line=dict(width=1.2, color="#FFFFFF")),
            hovertemplate="<b>%{y}</b><br>Prior Equilibrium Π: %{x:.2%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=posts,
            y=ordered,
            mode="markers+text",
            name="BL Signal Posterior (μ_BL)",
            text=[f"{d * 10_000:+.0f} bps" if abs(d) >= 1e-4 else "" for d in deltas],
            textposition="middle right",
            textfont=dict(size=10),
            marker=dict(
                size=11,
                color=[EMERALD if d > 1e-5 else (CRIMSON if d < -1e-5 else PRIMARY) for d in deltas],
                symbol="diamond",
                line=dict(width=1.2, color="#FFFFFF"),
            ),
            customdata=[d * 10_000 for d in deltas],
            hovertemplate=(
                "<b>%{y}</b><br>"
                "Posterior Return μ_BL: <b>%{x:.2%}</b><br>"
                "Signal Tilt: %{customdata:+.0f} bps<extra></extra>"
            ),
        )
    )

    _apply_base_layout(
        fig,
        title=f"Glass-Box Signal Bridge — Prior Equilibrium (Π) vs. BL Posterior (δ={diag.risk_aversion_delta:.2f}, τ={diag.tau:.2f})",
        height=max(390, 28 * len(ordered) + 120),
        xaxis_title="Annualized Expected Return",
        yaxis_title=None,
    )
    fig.update_xaxes(tickformat=".1%")
    fig.update_layout(
        title=dict(y=0.97, yanchor="top"),
        margin=dict(l=72, r=76, t=82, b=52),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
    )
    return fig


def plot_weights_vs_risk_contribution(result: SolverResult) -> go.Figure:
    """Side-by-side Portfolio Weight (%) vs. Volatility Risk Contribution (%) per active asset."""
    fig = go.Figure()
    active = [
        t for t, w in result.weights.items() if w > 0.002 or abs(result.risk_contributions.get(t, 0.0)) > 0.002
    ]
    if not active:
        active = list(result.weights.keys())
    ordered = sorted(active, key=lambda t: result.weights.get(t, 0.0), reverse=True)[:16]
    ordered = list(reversed(ordered))

    w_vals = [result.weights.get(t, 0.0) for t in ordered]
    rc_vals = [result.risk_contributions.get(t, 0.0) for t in ordered]

    fig.add_trace(
        go.Bar(
            y=ordered,
            x=w_vals,
            orientation="h",
            name="Capital Weight (%)",
            marker=dict(color=PRIMARY),
            hovertemplate="<b>%{y}</b><br>Capital Weight: %{x:.2%}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Bar(
            y=ordered,
            x=rc_vals,
            orientation="h",
            name="Risk Contribution (%)",
            marker=dict(color=AMBER),
            hovertemplate="<b>%{y}</b><br>Risk Contribution: %{x:.2%}<extra></extra>",
        )
    )

    _apply_base_layout(
        fig,
        title=f"Capital Weight vs. Risk Contribution — {result.display_name}",
        height=max(380, 32 * len(ordered) + 120),
        xaxis_title="Share of Portfolio Capital / Total Risk",
        yaxis_title=None,
    )
    fig.update_xaxes(tickformat=".0%")
    fig.update_layout(
        barmode="group",
        title=dict(y=0.97, yanchor="top"),
        margin=dict(l=72, r=32, t=82, b=52),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0.0),
    )
    return fig


def plot_solver_horse_race_weights(horse_race: HorseRaceResult) -> go.Figure:
    """Annotated multi-solver allocation heatmap comparing all 6 discrete methods side-by-side."""
    fig = go.Figure()
    if not horse_race.results:
        return _apply_base_layout(fig, title="Solver Horse Race — Weight Matrix", height=380)

    methods = list(horse_race.results.values())
    all_tickers = sorted({t for r in methods for t in r.weights.keys()})
    # Keep top 18 tickers by max weight across all 6 solvers so heatmap remains crisp.
    ranked_tickers = sorted(
        all_tickers,
        key=lambda t: max(r.weights.get(t, 0.0) for r in methods),
        reverse=True,
    )[:18]

    y_labels = [r.display_name for r in methods]
    z_mat = np.array(
        [[r.weights.get(t, 0.0) for t in ranked_tickers] for r in methods],
        dtype=float,
    )

    fig.add_trace(
        go.Heatmap(
            z=z_mat,
            x=ranked_tickers,
            y=y_labels,
            zmin=0.0,
            zmax=max(float(z_mat.max()), 0.10),
            colorscale="Blues",
            text=np.where(z_mat >= 0.005, np.char.add(np.round(z_mat * 100.0, 1).astype(str), "%"), "—"),
            texttemplate="%{text}",
            textfont=dict(size=11),
            colorbar=dict(title=dict(text="Weight", side="top"), tickformat=".0%", thickness=12),
            hovertemplate="<b>%{y}</b><br>Ticker: %{x}<br>Allocation: %{z:.2%}<extra></extra>",
        )
    )

    _apply_base_layout(
        fig,
        title="Multi-Solver Allocation Heatmap (6 Discrete Methods × Active Universe)",
        height=max(360, 48 * len(methods) + 120),
        xaxis_title="Asset Ticker",
        yaxis_title=None,
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(showgrid=False, autorange="reversed")
    fig.update_layout(margin=dict(l=215, r=52, t=68, b=56))
    return fig


def plot_solver_horse_race_scatter(
    horse_race: HorseRaceResult,
    max_volatility_cap: float | None = None,
) -> go.Figure:
    """Risk vs. Return scatter contrasting all 6 discrete solvers with Effective N bubble sizing."""
    fig = go.Figure()
    if not horse_race.results:
        return _apply_base_layout(fig, title="Solver Horse Race — Risk vs. Return", height=420)

    methods = list(horse_race.results.values())
    pos_map = _assign_collision_free_textpositions(
        [(r.method.value, float(r.annualized_vol), float(r.expected_return)) for r in methods],
        proximity_threshold=0.18,
    )

    palette = {
        "bl_mvo": EMERALD,
        "classic_mvo": PRIMARY,
        "gmv": TEAL,
        "risk_parity": AMBER,
        "hrp": VIOLET,
        "reverse_mvo": SLATE,
    }

    short_labels = {
        "bl_mvo": "BL MVO",
        "classic_mvo": "Classic MVO",
        "gmv": "GMV",
        "risk_parity": "Risk Parity",
        "hrp": "HRP",
        "reverse_mvo": "Reverse MVO",
    }

    for r in methods:
        is_primary = r.method == horse_race.primary_method
        text_pos = pos_map.get(r.method.value, "top center")
        # Nudge Classic MVO (or any solver sitting directly on the vol cap) to bottom left to avoid vline collision.
        if (
            max_volatility_cap is not None
            and abs(r.annualized_vol - max_volatility_cap) <= 0.012
            and r.method.value == "classic_mvo"
        ):
            text_pos = "bottom left"
        fig.add_trace(
            go.Scatter(
                x=[r.annualized_vol],
                y=[r.expected_return],
                mode="markers+text",
                name=r.display_name + (" ★" if is_primary else ""),
                text=[short_labels.get(r.method.value, r.display_name)],
                textposition=text_pos,
                textfont=dict(size=11),
                marker=dict(
                    symbol="star" if is_primary else "circle",
                    size=20 if is_primary else min(max(11.0 + r.effective_n * 0.9, 12.0), 22.0),
                    color=palette.get(r.method.value, PRIMARY),
                    line=dict(width=2.0 if is_primary else 1.2, color="#FFFFFF"),
                ),
                hovertemplate=(
                    f"<b>{r.display_name}</b><br>"
                    "Annualized Volatility: %{x:.2%}<br>"
                    "Expected Return: %{y:.2%}<br>"
                    f"Sharpe Ratio: {r.sharpe_ratio:.2f}<br>"
                    f"Effective N: {r.effective_n:.1f} | Turnover: {r.turnover_one_way:.1%}<extra></extra>"
                ),
            )
        )

    if max_volatility_cap is not None:
        fig.add_vline(
            x=max_volatility_cap,
            line_width=2.0,
            line_dash="dashdot",
            line_color=CRIMSON,
            annotation_text=f"IPS Vol Cap ({max_volatility_cap:.2%})",
            annotation_position="top left",
            annotation_xshift=-8,
            annotation_font=dict(size=11, color=CRIMSON),
        )

    _apply_base_layout(
        fig,
        title="Solver Horse Race — Risk vs. Return (★ = Active Method, Size = Diversification Effective N)",
        height=470,
        xaxis_title="Annualized Portfolio Volatility",
        yaxis_title="Annualized Expected Return",
    )
    fig.update_xaxes(tickformat=".1%", rangemode="tozero")
    fig.update_yaxes(tickformat=".1%")
    fig.update_layout(
        title=dict(y=0.97, yanchor="top"),
        margin=dict(l=64, r=32, t=60, b=95),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.28,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Phase 3 Stage 4 Decision Ledger & 3-Curve Shadow NAV Charts
# ---------------------------------------------------------------------------


def plot_shadow_nav_curves(
    nav_df: pd.DataFrame,
    decision_checkpoints: list[tuple[str, bool]] | None = None,
) -> go.Figure:
    """3-Curve Mark-to-Market Shadow NAV (Policy SAA, Pure System, Discretionary) + SPY Benchmark."""
    fig = go.Figure()
    if nav_df is None or nav_df.empty:
        return _apply_base_layout(fig, title="3-Curve Shadow NAV Replay — No History Recorded", height=440)

    x = pd.to_datetime(nav_df["nav_date"])

    fig.add_trace(
        go.Scatter(
            x=x,
            y=nav_df["policy_saa_nav"],
            mode="lines",
            name="Policy SAA (Baseline)",
            line=dict(color=SLATE, width=2.2, dash="dash"),
            hovertemplate="Policy SAA: %{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=nav_df["pure_system_nav"],
            mode="lines",
            name="Pure System (Signal Bus Optimal)",
            line=dict(color=PRIMARY, width=2.6),
            hovertemplate="Pure System: %{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=nav_df["discretionary_nav"],
            mode="lines",
            name="Discretionary / Approved (Actual)",
            line=dict(color=EMERALD, width=3.1),
            hovertemplate="Discretionary: %{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=nav_df["benchmark_spy_nav"],
            mode="lines",
            name="SPY Benchmark",
            line=dict(color=AMBER, width=1.6, dash="dot"),
            opacity=0.72,
            hovertemplate="SPY: %{y:.2f}<extra></extra>",
        )
    )

    # Annotate chronological rebalance checkpoints (highlighting human overrides cleanly).
    if decision_checkpoints:
        for dt_str, is_override in decision_checkpoints:
            fig.add_vline(
                x=pd.Timestamp(dt_str),
                line_width=1.3 if is_override else 1.0,
                line_dash="dashdot" if is_override else "dot",
                line_color=CRIMSON if is_override else "rgba(148, 163, 184, 0.45)",
                opacity=0.80,
            )

    _apply_base_layout(
        fig,
        title="3-Curve Mark-to-Market Shadow NAV Replay (Indexed to 100 · Vertical Lines = Decision Checkpoints)",
        height=450,
        xaxis_title=None,
        yaxis_title="Indexed Shadow NAV (Start = 100)",
    )
    fig.update_layout(
        hovermode="x unified",
        title=dict(y=0.97, yanchor="top"),
        margin=dict(l=62, r=30, t=64, b=86),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
        ),
    )
    return fig


def plot_alpha_attribution_waterfall(metrics: ShadowNavMetrics) -> go.Figure:
    """Decompose Total Active Alpha (bps) into System Signal Alpha + Human Override Alpha."""
    sys_bps = float(metrics.system_signal_alpha_bps)
    hum_bps = float(metrics.human_override_alpha_bps)
    tot_bps = float(metrics.total_active_alpha_bps)

    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            measure=["relative", "relative", "total"],
            x=["System Signal Alpha<br>(Pure System − Policy)", "Human Override Alpha<br>(Approved − Pure System)", "Total Active Alpha<br>(Approved − Policy)"],
            y=[sys_bps, hum_bps, tot_bps],
            text=[f"{sys_bps:+.0f} bps", f"{hum_bps:+.0f} bps", f"{tot_bps:+.0f} bps"],
            textposition="outside",
            textfont=dict(size=12),
            connector=dict(line=dict(color=AXIS_LINE_COLOR, width=1.4, dash="dot")),
            increasing=dict(marker=dict(color=EMERALD)),
            decreasing=dict(marker=dict(color=CRIMSON)),
            totals=dict(marker=dict(color=PRIMARY)),
            hovertemplate="<b>%{x}</b><br>Contribution: <b>%{y:+.1f} bps</b><extra></extra>",
        )
    )

    _apply_base_layout(
        fig,
        title="Active Alpha Decomposition (System Signal vs. Human Override)",
        height=410,
        xaxis_title=None,
        yaxis_title="Cumulative Active Alpha (bps)",
    )
    endpoints = [0.0, sys_bps, sys_bps + hum_bps, tot_bps]
    lo_y = min(endpoints)
    hi_y = max(endpoints)
    span = max(hi_y - lo_y, 60.0)
    pad = span * 0.26
    fig.update_yaxes(range=[lo_y - pad, hi_y + pad])
    fig.add_hline(y=0.0, line_width=1.2, line_color=AXIS_LINE_COLOR)
    fig.update_layout(showlegend=False, margin=dict(l=62, r=28, t=66, b=82))
    return fig


def plot_shadow_drawdowns(nav_df: pd.DataFrame) -> go.Figure:
    """Underwater drawdown comparison across Policy SAA, Pure System, Discretionary, and SPY."""
    fig = go.Figure()
    if nav_df is None or nav_df.empty:
        return _apply_base_layout(fig, title="Shadow NAV Underwater Drawdowns", height=350)

    x = pd.to_datetime(nav_df["nav_date"])

    def _dd(col: str) -> np.ndarray:
        vals = nav_df[col].to_numpy(dtype=float)
        peaks = np.maximum.accumulate(vals)
        return vals / np.maximum(peaks, 1e-12) - 1.0

    for col, label, color, dash, fill in (
        ("policy_saa_nav", "Policy SAA", SLATE, "dash", None),
        ("pure_system_nav", "Pure System", PRIMARY, "solid", None),
        ("discretionary_nav", "Discretionary / Approved", EMERALD, "solid", "tozeroy"),
        ("benchmark_spy_nav", "SPY Benchmark", AMBER, "dot", None),
    ):
        fig.add_trace(
            go.Scatter(
                x=x,
                y=_dd(col),
                mode="lines",
                name=label,
                line=dict(color=color, width=2.2 if col == "discretionary_nav" else 1.7, dash=dash),
                fill=fill,
                fillcolor="rgba(34, 197, 94, 0.10)" if fill else None,
                hovertemplate="%{y:.2%}<extra>" + label + "</extra>",
            )
        )

    _apply_base_layout(
        fig,
        title="Underwater Drawdown Comparison (Peak-to-Trough Risk Audit)",
        height=360,
        xaxis_title=None,
        yaxis_title="Drawdown from Peak",
    )
    fig.update_yaxes(tickformat=".1%", zeroline=True, zerolinecolor=AXIS_LINE_COLOR)
    fig.update_layout(
        hovermode="x unified",
        title=dict(y=0.97, yanchor="top"),
        margin=dict(l=62, r=28, t=62, b=76),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
        ),
    )
    return fig


# ---------------------------------------------------------------------------
# Phase 4 Causal Historical Walk-Forward Replay Charts
# ---------------------------------------------------------------------------


def plot_walkforward_nav_curves(nav_df: pd.DataFrame) -> go.Figure:
    """Plot $100 growth curves for Policy SAA, Causal Tactical, and SPY with macro/credit regime bands."""
    fig = go.Figure()
    if nav_df is None or nav_df.empty:
        return _apply_base_layout(fig, title="Causal Historical Walk-Forward Replay — No Data", height=440)

    x = pd.to_datetime(nav_df.index)
    x_min, x_max = x.min(), x.max()

    # Overlay subtle shaded stress bands only where they intersect the active replay window.
    stress_bands = (
        ("2022 Rate-Hike Bear", pd.Timestamp("2022-01-01"), pd.Timestamp("2022-10-12"), "rgba(239, 68, 68, 0.08)"),
        ("2025-2026 Spread Widening", pd.Timestamp("2025-09-01"), x_max, "rgba(245, 158, 11, 0.08)"),
    )
    for label, b_start, b_end, fill_rgba in stress_bands:
        lo = max(b_start, x_min)
        hi = min(b_end, x_max)
        if hi > lo + pd.Timedelta(days=15):
            fig.add_vrect(
                x0=lo,
                x1=hi,
                fillcolor=fill_rgba,
                line_width=0,
                layer="below",
                annotation_text=label,
                annotation_position="top left",
                annotation_font=dict(size=10, color=SLATE),
            )

    fig.add_trace(
        go.Scatter(
            x=x,
            y=nav_df["Policy SAA"],
            mode="lines",
            name="Policy SAA (Static Prior)",
            line=dict(color=SLATE, width=2.2, dash="dash"),
            hovertemplate="Policy SAA: $%{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=nav_df["Causal Tactical"],
            mode="lines",
            name="Causal Tactical (Point-in-Time Signal Bus)",
            line=dict(color=PRIMARY, width=3.0),
            hovertemplate="Causal Tactical: $%{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x,
            y=nav_df["SPY Benchmark"],
            mode="lines",
            name="SPY Benchmark",
            line=dict(color=AMBER, width=1.8, dash="dot"),
            opacity=0.80,
            hovertemplate="SPY: $%{y:.2f}<extra></extra>",
        )
    )

    _apply_base_layout(
        fig,
        title="Out-of-Sample Causal Walk-Forward NAV ($100 Start · Zero Look-Ahead)",
        height=450,
        xaxis_title=None,
        yaxis_title="Growth of $100 (Net of Slippage)",
    )
    fig.update_yaxes(tickprefix="$")
    fig.update_layout(
        hovermode="x unified",
        title=dict(y=0.97, yanchor="top"),
        margin=dict(l=64, r=30, t=66, b=86),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
        ),
    )
    return fig


def plot_walkforward_weight_evolution(weights_history_df: pd.DataFrame) -> go.Figure:
    """Stacked area chart showing dynamic asset-class rotation across historical rebalances."""
    fig = go.Figure()
    if weights_history_df is None or weights_history_df.empty:
        return _apply_base_layout(fig, title="Historical Allocation Evolution — No Data", height=390)

    x = pd.to_datetime(weights_history_df.index)
    palette = (
        ("Equities", PRIMARY),
        ("Sovereign Bonds", TEAL),
        ("Credit", VIOLET),
        ("Real Assets", AMBER),
        ("Cash", SLATE),
    )
    for col, color in palette:
        if col not in weights_history_df.columns:
            continue
        fig.add_trace(
            go.Scatter(
                x=x,
                y=weights_history_df[col],
                mode="lines",
                name=col,
                stackgroup="one",
                line=dict(width=1.2, color=color),
                hovertemplate=f"{col}: %{{y:.1%}}<extra></extra>",
            )
        )

    _apply_base_layout(
        fig,
        title="Causal Tactical Asset-Class Allocation Evolution Across Rebalances",
        height=390,
        xaxis_title=None,
        yaxis_title="Portfolio Weight",
    )
    fig.update_yaxes(tickformat=".0%", range=[0.0, 1.02])
    fig.update_layout(
        hovermode="x unified",
        title=dict(y=0.97, yanchor="top"),
        margin=dict(l=62, r=28, t=64, b=82),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.20,
            xanchor="left",
            x=0.0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=11),
        ),
    )
    return fig
