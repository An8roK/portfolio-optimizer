"""Quantitative Optimizer Sandbox (route '/optimizer', standalone or '?ips_version_id=' handoff)."""

from __future__ import annotations

import pandas as pd
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from core.engine.contracts import ConstraintSpec, PortfolioResult
from core.engine.data import DataValidationError, parse_tickers
from core.engine.metrics import (
    INITIAL_CAPITAL,
    build_metrics_comparison_table,
    compute_growth_and_drawdown,
    compute_metrics,
    compute_portfolio_daily_returns,
    compute_regime_backtest,
)
from core.engine.optimizer import (
    DEFAULT_MC_PORTFOLIOS,
    FRONTIER_POINTS,
    OptimizationError,
    compute_efficient_frontier,
    compute_equal_weight_portfolio,
    compute_return_stats,
    compute_sensitivity_grid,
    get_feasible_return_range,
    optimize_from_constraint_spec,
    optimize_max_sharpe,
    optimize_min_variance,
    optimize_target_return,
    run_monte_carlo,
    validate_weight_bounds,
)
from db.repository import get_ips_version
from db.session import DatabaseConfigError, get_session
from ui.cache import load_market_data_with_sources
from ui.charts import (
    plot_backtest_growth,
    plot_correlation_heatmap,
    plot_efficient_frontier,
    plot_ips_weights,
    plot_sensitivity_sharpe_heatmap,
    plot_sensitivity_weight_heatmap,
    plot_underwater_drawdown,
)
from ui.components import (
    clear_handoff_tickers,
    get_active_mandate_context,
    render_process_ribbon,
)

DEFAULT_TICKERS = "AAPL, MSFT, NVDA, TLT, GLD"


def _build_portfolio_summary_table(portfolios: list[PortfolioResult]) -> pd.DataFrame:
    rows = [
        {
            "Portfolio": p.name,
            "Expected Return": f"{p.expected_return:.2%}",
            "Annualized Volatility": f"{p.volatility:.2%}",
            "Sharpe Ratio": f"{p.sharpe_ratio:.2f}",
            "Top Holding": f"{p.weights.idxmax()} ({p.weights.max():.1%})",
            "Binding Constraints": ", ".join(p.binding_constraints) if p.binding_constraints else "—",
        }
        for p in portfolios
    ]
    return pd.DataFrame(rows)


def _build_asset_allocation_table(
    weights: pd.Series,
    mean_returns: pd.Series,
    cov_matrix: pd.DataFrame,
    spec: ConstraintSpec | None = None,
) -> pd.DataFrame:
    vols = cov_matrix.to_numpy().diagonal() ** 0.5
    vol_series = pd.Series(vols, index=cov_matrix.index)
    ordered = weights.sort_values(ascending=False)
    lows_map: dict[str, float] = {}
    highs_map: dict[str, float] = {}
    if spec is not None:
        lo_arr, hi_arr = spec.resolve_bounds(list(ordered.index))
        lows_map = dict(zip(ordered.index, lo_arr))
        highs_map = dict(zip(ordered.index, hi_arr))

    rows = []
    for ticker, w in ordered.items():
        row = {
            "Ticker": ticker,
            "Optimal Weight": f"{w:.2%}",
            "$10,000 Allocation": f"${w * INITIAL_CAPITAL:,.0f}",
            "Standalone Ann. Return": f"{mean_returns[ticker]:.2%}",
            "Standalone Ann. Volatility": f"{vol_series[ticker]:.2%}",
        }
        if spec is not None:
            row["IPS Bound"] = f"[{lows_map[ticker]:.0%}, {highs_map[ticker]:.0%}]"
        rows.append(row)
    return pd.DataFrame(rows)


def _load_ips_handoff() -> tuple[ConstraintSpec | None, str | None, str | None]:
    """Load ConstraintSpec from PostgreSQL if ?ips_version_id=<id> is present in query_params."""
    raw_id = st.query_params.get("ips_version_id")
    if not raw_id:
        return None, None, None

    try:
        version_id = int(str(raw_id))
    except ValueError:
        st.warning(f"Invalid ips_version_id query parameter '{raw_id}'. Running in Freeform Sandbox.")
        return None, None, None

    try:
        with get_session() as session:
            ips_ver = get_ips_version(session, version_id)
            if ips_ver is None:
                st.warning(f"IPS version #{version_id} was not found in PostgreSQL. Running in Freeform Sandbox.")
                return None, None, None
            spec = ConstraintSpec.model_validate(ips_ver.compiled_constraints_json)
            banner_title = f"Loaded from IPS v{ips_ver.version_num} — {ips_ver.client.name}"
            banner_detail = ips_ver.client.persona_tag
            return spec, banner_title, banner_detail
    except (DatabaseConfigError, SQLAlchemyError) as exc:
        st.warning(f"Could not load IPS version #{version_id} from PostgreSQL ({exc}). Using Freeform Sandbox.")
        return None, None, None


def render_quant_sandbox() -> None:
    loaded_spec, banner_title, banner_detail = _load_ips_handoff()
    ips_mode = loaded_spec is not None
    mandate_ctx = get_active_mandate_context()
    from_signal_bus = st.query_params.get("source") == "signal_bus"
    handoff_tickers: list[str] = (
        list(mandate_ctx.get("active_tickers", []))
        if from_signal_bus and mandate_ctx and len(mandate_ctx.get("active_tickers", [])) >= 2
        else []
    )

    ribbon_mandate = (
        f"{mandate_ctx['client_name']} · IPS v{mandate_ctx.get('version_num', 1)}"
        if mandate_ctx and mandate_ctx.get("client_name")
        else (banner_title or "Freeform Quantitative Sandbox")
    )
    ribbon_summary = (
        f"{len(handoff_tickers)} Signal-Bus filtered tickers loaded"
        if handoff_tickers
        else ("IPS Policy Constraints Active" if ips_mode else "Stateless MVO Mode")
    )
    render_process_ribbon(
        active_stage=3,
        mandate_label=ribbon_mandate,
        funnel_summary=ribbon_summary,
    )

    st.title("3. Quantitative Optimizer Sandbox")
    st.caption(
        "Stateless Markowitz mean-variance optimizer with Ledoit-Wolf shrinkage, bounded Monte Carlo, "
        "SPY & market-regime backtesting, and sensitivity heatmaps."
    )

    # --- Active IPS Policy / Signal Bus Handoff Banner ---
    if (ips_mode and loaded_spec is not None) or handoff_tickers:
        b_left, b_right = st.columns([4.2, 1.3])
        with b_left:
            details = []
            if loaded_spec is not None:
                if loaded_spec.max_volatility is not None:
                    details.append(f"Max Vol ≤ {loaded_spec.max_volatility:.2%}")
                if loaded_spec.max_cvar_95 is not None:
                    details.append(f"95% Daily CVaR ≤ {loaded_spec.max_cvar_95:.2%}")
                if loaded_spec.min_liquidity_pct > 0:
                    details.append(f"Liquidity Floor ≥ {loaded_spec.min_liquidity_pct:.1%}")
                if loaded_spec.excluded_tickers:
                    details.append(f"Excluded: {', '.join(loaded_spec.excluded_tickers)}")
                if loaded_spec.max_weights:
                    caps = ", ".join(f"{k}≤{v:.0%}" for k, v in loaded_spec.max_weights.items())
                    details.append(f"Overrides: {caps}")
            if handoff_tickers:
                details.append(f"Signal Bus Funnel: {len(handoff_tickers)} tickers")
            title_txt = banner_title or (
                f"Filtered Universe from Signal Bus — {mandate_ctx['client_name']}"
                if mandate_ctx and mandate_ctx.get("client_name")
                else "Filtered Signal Bus Universe"
            )
            detail_txt = f" ({banner_detail})" if banner_detail else ""
            st.info(
                f"🏛️ **{title_txt}**{detail_txt}  \n"
                + (" · ".join(details) if details else "Standard compiled IPS constraints active.")
            )
        with b_right:
            if st.button("Reset to Freeform Sandbox", type="secondary", use_container_width=True):
                clear_handoff_tickers()
                st.query_params.clear()
                st.rerun()

    # --- Sidebar Controls (Signal Bus / IPS-seeded or Freeform defaults) ---
    with st.sidebar:
        st.header("Quant Sandbox Controls")
        if ips_mode or handoff_tickers:
            if st.button("← Back to 2. Signal Bus", use_container_width=True):
                st.switch_page("pages/signal_bus.py")
            if st.button("← Back to 1. IPS Studio", use_container_width=True):
                st.switch_page("pages/ips_workbench.py")
            st.caption("Controls pre-loaded from active mandate / Signal Bus funnel.")

        if handoff_tickers:
            # Cap initial freeform basket to 16 tickers to keep initial interactive solve snappy.
            default_tickers_str = ", ".join(handoff_tickers[:16])
        elif ips_mode and loaded_spec:
            default_tickers_str = ", ".join(loaded_spec.tickers)
        else:
            default_tickers_str = DEFAULT_TICKERS
        raw_tickers = st.text_area(
            "Ticker Basket",
            value=default_tickers_str,
            height=72,
            help="Enter 2 or more Yahoo Finance ticker symbols separated by commas or spaces.",
        )

        lookback_years = st.slider(
            "Lookback Window (Years)",
            min_value=1,
            max_value=10,
            value=int(loaded_spec.lookback_years) if ips_mode and loaded_spec else 5,
            step=1,
        )

        risk_free_pct = st.number_input(
            "Risk-Free Rate (%)",
            min_value=0.0,
            max_value=15.0,
            value=round(loaded_spec.risk_free_rate * 100.0, 2) if ips_mode and loaded_spec else 4.25,
            step=0.25,
            format="%.2f",
        )
        risk_free_rate = risk_free_pct / 100.0

        use_ledoit_wolf = st.checkbox(
            "Ledoit-Wolf Covariance Shrinkage",
            value=bool(loaded_spec.use_ledoit_wolf) if ips_mode and loaded_spec else True,
            help="Analytically shrinks sample covariance toward scaled identity to stabilize weights out of sample.",
        )

        st.subheader("Long-Only Weight Bounds")
        col_min, col_max = st.columns(2)
        with col_min:
            min_weight_pct = st.number_input(
                "Min Weight (%)",
                min_value=0.0,
                max_value=100.0,
                value=round(loaded_spec.default_min_weight * 100.0, 1) if ips_mode and loaded_spec else 0.0,
                step=1.0,
                format="%.1f",
            )
        with col_max:
            max_weight_pct = st.number_input(
                "Max Weight (%)",
                min_value=0.0,
                max_value=100.0,
                value=round(loaded_spec.default_max_weight * 100.0, 1) if ips_mode and loaded_spec else 40.0,
                step=1.0,
                format="%.1f",
            )
        min_weight = min_weight_pct / 100.0
        max_weight = max_weight_pct / 100.0

        obj_options = ["Max Sharpe", "Min Variance", "Target Return"]
        default_obj_idx = (
            obj_options.index(loaded_spec.objective) if ips_mode and loaded_spec else 0
        )
        objective = st.selectbox(
            "Optimization Objective",
            options=obj_options,
            index=default_obj_idx,
        )
        target_return_placeholder = st.container()

    # --- Input Validation & Market Data Download ---
    try:
        tickers = parse_tickers(raw_tickers)
        if not ips_mode:
            validate_weight_bounds(len(tickers), min_weight, max_weight)
    except (DataValidationError, OptimizationError) as exc:
        st.error(str(exc))
        st.stop()

    with st.spinner("Loading cached market history (BigQuery Gold ETFs + yfinance fallback)..."):
        try:
            bundle, full_history, source_map = load_market_data_with_sources(tuple(tickers), lookback_years)
        except DataValidationError as exc:
            st.error(str(exc))
            st.stop()

    bq_cnt = sum(1 for t in tickers if source_map.get(t) == "bigquery")
    yf_cnt = sum(1 for t in tickers if source_map.get(t) == "yfinance")
    if bq_cnt > 0 and yf_cnt > 0:
        data_badge = f"BigQuery ETF Cache ({bq_cnt}) + Live yfinance Fallback ({yf_cnt})"
    elif bq_cnt > 0:
        data_badge = f"BigQuery Gold ETF Cache ({bq_cnt}/{len(tickers)})"
    else:
        data_badge = f"Live yfinance Fallback ({yf_cnt}/{len(tickers)})"

    if bundle.truncated:
        st.info(
            f"Requested {lookback_years}Y lookback, but overlapping history across all tickers "
            f"spans {bundle.actual_years:.1f} years "
            f"({bundle.start_date.strftime('%Y-%m-%d')} to {bundle.end_date.strftime('%Y-%m-%d')})."
        )

    # Assemble effective ConstraintSpec when IPS handoff is active (respecting live sidebar tweaks).
    active_spec: ConstraintSpec | None = None
    if ips_mode and loaded_spec is not None:
        active_spec = loaded_spec.model_copy(
            update={
                "tickers": tickers,
                "default_min_weight": min_weight,
                "default_max_weight": max_weight,
                "objective": objective,
                "risk_free_rate": risk_free_rate,
                "lookback_years": lookback_years,
                "use_ledoit_wolf": use_ledoit_wolf,
            }
        )

    # --- Core Optimization & Simulation ---
    try:
        stats = compute_return_stats(bundle.asset_prices, use_ledoit_wolf=use_ledoit_wolf)
        gmv = optimize_min_variance(stats, risk_free_rate, min_weight, max_weight, spec=active_spec)
        tangency = optimize_max_sharpe(stats, risk_free_rate, min_weight, max_weight, spec=active_spec)
        equal_weight = compute_equal_weight_portfolio(stats, risk_free_rate)
        min_feasible_ret, max_feasible_ret = get_feasible_return_range(
            stats, min_weight, max_weight, spec=active_spec
        )

        if objective == "Max Sharpe":
            active_portfolio = tangency
        elif objective == "Min Variance":
            active_portfolio = gmv
        else:
            lower_ret = gmv.expected_return
            upper_ret = max(max_feasible_ret, lower_ret)
            min_pct = round(lower_ret * 100.0, 2)
            max_pct = round(upper_ret * 100.0, 2)
            with target_return_placeholder:
                if max_pct <= min_pct:
                    target_ret = lower_ret
                    st.caption(f"Single feasible return point: {target_ret:.2%}")
                else:
                    default_target = min(max(tangency.expected_return, lower_ret), upper_ret)
                    default_pct = min(max(round(default_target * 100.0, 2), min_pct), max_pct)
                    target_pct = st.slider(
                        "Target Annual Return (%)",
                        min_value=min_pct,
                        max_value=max_pct,
                        value=default_pct,
                        step=0.10,
                        format="%.2f%%",
                    )
                    target_ret = min(max(target_pct / 100.0, min_feasible_ret), max_feasible_ret)
            active_portfolio = optimize_target_return(
                stats=stats,
                target_return=target_ret,
                risk_free_rate=risk_free_rate,
                min_weight=min_weight,
                max_weight=max_weight,
                spec=active_spec,
            )

        frontier_df = compute_efficient_frontier(
            stats=stats,
            risk_free_rate=risk_free_rate,
            min_weight=min_weight,
            max_weight=max_weight,
            n_points=FRONTIER_POINTS,
            spec=active_spec,
        )
        # When IPS mode is active, compute unconstrained baseline frontier to visualize constraint impact.
        unconstrained_frontier_df = (
            compute_efficient_frontier(
                stats=stats,
                risk_free_rate=risk_free_rate,
                min_weight=0.0,
                max_weight=1.0,
                n_points=FRONTIER_POINTS,
                spec=None,
            )
            if active_spec is not None
            else None
        )
        mc_df = run_monte_carlo(
            stats=stats,
            risk_free_rate=risk_free_rate,
            min_weight=min_weight,
            max_weight=max_weight,
            n_portfolios=DEFAULT_MC_PORTFOLIOS,
            spec=active_spec,
        )
    except OptimizationError as exc:
        st.error(str(exc))
        st.stop()

    # --- Backtest & Institutional Metrics ---
    spy_daily_returns = bundle.benchmark_prices.pct_change().dropna()
    port_daily_returns = compute_portfolio_daily_returns(stats.daily_returns, active_portfolio.weights)

    port_metrics = compute_metrics(port_daily_returns, spy_daily_returns, risk_free_rate)
    spy_metrics = compute_metrics(spy_daily_returns, spy_daily_returns, risk_free_rate)

    port_growth, port_dd = compute_growth_and_drawdown(port_daily_returns)
    spy_growth, spy_dd = compute_growth_and_drawdown(spy_daily_returns)

    # --- Top Executive KPI Bar ---
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Expected Return (MVO)", f"{active_portfolio.expected_return:.2%}")
    k2.metric("Annualized Volatility", f"{active_portfolio.volatility:.2%}")
    k3.metric("Sharpe Ratio", f"{active_portfolio.sharpe_ratio:.2f}")
    k4.metric("Max Drawdown (Backtest)", f"{port_metrics.max_drawdown:.2%}")

    cov_label = (
        f"Ledoit-Wolf Shrinkage (δ={stats.shrinkage_delta:.2f})"
        if use_ledoit_wolf
        else "Sample Covariance"
    )
    st.caption(
        f"Active Objective: **{active_portfolio.name}** | "
        f"Estimator: **{cov_label}** | "
        f"Data Source: **`{data_badge}`** | "
        f"Sample: **{bundle.start_date.strftime('%Y-%m-%d')} → {bundle.end_date.strftime('%Y-%m-%d')}** "
        f"({len(stats.daily_returns):,} trading days) | "
        f"Risk-Free Rate: **{risk_free_rate:.2%}**"
    )

    # --- Four Main Analysis Tabs ---
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "1. Efficient Frontier & Monte Carlo",
            "2. IPS Allocation & Correlation",
            "3. Backtest vs. SPY & Regimes",
            "4. Sensitivity Analysis",
        ]
    )

    with tab1:
        show_full_tail = False
        if active_spec is not None and active_spec.max_volatility is not None:
            show_full_tail = st.toggle(
                "Show full unconstrained tail",
                value=False,
                help="Expand volatility axis to show the full unconstrained universe tail (or double-click chart to autoscale).",
            )

        frontier_fig = plot_efficient_frontier(
            mc_df=mc_df,
            frontier_df=frontier_df,
            tangency=tangency,
            gmv=gmv,
            equal_weight=equal_weight,
            risk_free_rate=risk_free_rate,
            selected_portfolio=active_portfolio,
            unconstrained_frontier_df=unconstrained_frontier_df,
            max_volatility_cap=active_spec.max_volatility if active_spec else None,
            show_full_unconstrained_tail=show_full_tail,
        )
        st.plotly_chart(frontier_fig, theme="streamlit", width="stretch")

        summary_portfolios = [tangency, gmv, equal_weight]
        if active_portfolio.name == "Target Return":
            summary_portfolios.insert(0, active_portfolio)
        st.subheader("Portfolio Comparison")
        st.dataframe(
            _build_portfolio_summary_table(summary_portfolios),
            width="stretch",
            hide_index=True,
        )

    with tab2:
        col_left, col_right = st.columns(2)
        with col_left:
            weights_fig = plot_ips_weights(
                weights=active_portfolio.weights,
                min_weight=min_weight,
                max_weight=max_weight,
                title=f"Optimal Portfolio Weights ({active_portfolio.name})",
            )
            st.plotly_chart(weights_fig, theme="streamlit", width="stretch")
        with col_right:
            corr_fig = plot_correlation_heatmap(stats.corr_matrix)
            st.plotly_chart(corr_fig, theme="streamlit", width="stretch")

        st.subheader("Asset Allocation & Standalone Risk Profile")
        st.dataframe(
            _build_asset_allocation_table(
                weights=active_portfolio.weights,
                mean_returns=stats.mean_returns,
                cov_matrix=stats.cov_matrix,
                spec=active_spec,
            ),
            width="stretch",
            hide_index=True,
        )

    with tab3:
        st.subheader("Institutional Performance Scorecard")
        scorecard = build_metrics_comparison_table(
            portfolio_metrics=port_metrics,
            spy_metrics=spy_metrics,
            portfolio_label=f"Portfolio ({active_portfolio.name})",
        )
        st.dataframe(scorecard, width="stretch", hide_index=True)

        growth_fig = plot_backtest_growth(
            port_growth=port_growth,
            spy_growth=spy_growth,
            portfolio_label=f"Portfolio ({active_portfolio.name})",
        )
        st.plotly_chart(growth_fig, theme="streamlit", width="stretch")

        dd_fig = plot_underwater_drawdown(
            port_dd=port_dd,
            spy_dd=spy_dd,
            portfolio_label=f"Portfolio ({active_portfolio.name})",
        )
        st.plotly_chart(dd_fig, theme="streamlit", width="stretch")

        regimes = compute_regime_backtest(port_daily_returns, spy_daily_returns)
        if regimes:
            st.subheader("Market & Volatility Regime Stress Backtest")
            regime_df = pd.DataFrame(
                [
                    {
                        "Regime": r.regime_name,
                        "Window": f"{r.start_date} → {r.end_date}",
                        "Days": r.trading_days,
                        "Portfolio Return": f"{r.portfolio_return:+.2%}",
                        "SPY Return": f"{r.spy_return:+.2%}",
                        "Portfolio Vol": f"{r.portfolio_volatility:.2%}",
                        "Portfolio Max DD": f"{r.portfolio_max_drawdown:.2%}",
                        "SPY Max DD": f"{r.spy_max_drawdown:.2%}",
                    }
                    for r in regimes
                ]
            )
            st.dataframe(regime_df, width="stretch", hide_index=True)

    with tab4:
        st.caption(
            "Evaluates how the optimal Maximum Sharpe portfolio and asset weights shift across "
            "lookback windows and risk-free rate assumptions."
        )
        try:
            validate_weight_bounds(len(tickers), min_weight, max_weight)
            sensitivity = compute_sensitivity_grid(
                history=full_history,
                tickers=tuple(tickers),
                min_weight=min_weight,
                max_weight=max_weight,
                current_rf=risk_free_rate,
                use_ledoit_wolf=use_ledoit_wolf,
            )
            sharpe_hm = plot_sensitivity_sharpe_heatmap(sensitivity)
            st.plotly_chart(sharpe_hm, theme="streamlit", width="stretch")

            default_ticker = active_portfolio.weights.idxmax()
            selected_ticker = st.selectbox(
                "Inspect Optimal Weight Shift for Asset",
                options=tickers,
                index=tickers.index(default_ticker),
            )
            weight_hm = plot_sensitivity_weight_heatmap(sensitivity, ticker=selected_ticker)
            st.plotly_chart(weight_hm, theme="streamlit", width="stretch")
        except OptimizationError as sens_exc:
            st.info(f"Sensitivity grid skipped under current bounds: {sens_exc}")


render_quant_sandbox()
