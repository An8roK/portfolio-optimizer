"""Theme-adaptive institutional Plotly visualizations (crisp in Streamlit dark & light modes)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from core.engine.contracts import PortfolioResult, SensitivityResult
from core.ips.goals import GoalSimulationResult
from core.ips.rebalancer import RebalancePlan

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
    fig = go.Figure(
        go.Heatmap(
            z=corr_matrix.to_numpy(dtype=float),
            x=list(corr_matrix.columns),
            y=list(corr_matrix.index),
            zmin=-1.0,
            zmax=1.0,
            zmid=0.0,
            colorscale="RdBu_r",
            text=np.round(corr_matrix.to_numpy(dtype=float), 2),
            texttemplate="%{text:.2f}",
            textfont=dict(size=12),
            colorbar=dict(title=dict(text="Corr", side="top"), thickness=12, len=0.82),
            hovertemplate="%{y} vs %{x}<br>Correlation: %{z:.3f}<extra></extra>",
        )
    )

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
