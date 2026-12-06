"""Stage 3: Glass-Box Multi-Solver & Standalone Quantitative Sandbox (route '/optimizer')."""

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
    optimize_max_sharpe,
    optimize_min_variance,
    optimize_target_return,
    run_monte_carlo,
    validate_weight_bounds,
)
from core.ips.compiler import compile_ips_to_constraints
from core.ips.intake import RRTTLLUProfile
from core.ips.presets import PERSONA_PRESETS, get_preset_by_name
from core.ledger.contracts import DecisionProposal
from core.ledger.service import commit_decision
from core.ledger.simulator import OVERRIDE_THRESHOLD_L1, compute_override_l1_delta
from core.signals.funnel import evaluate_universe_funnel
from core.solver.contracts import (
    SOLVER_DISPLAY_NAMES,
    SOLVER_SHORT_DESCRIPTIONS,
    OptimizationRequest,
    SolverMethod,
)
from core.solver.runner import (
    build_asset_metadata_from_snapshot,
    build_friction_trade_sheet,
    run_solver_horse_race,
    select_mandate_solver_universe,
    solve_portfolio,
)
from core.solver.views import build_policy_prior_weights, infer_risk_aversion_delta
from db.repository import get_ips_version, list_clients, list_ips_versions
from db.session import DatabaseConfigError, get_session
from ui.cache import load_market_data_with_sources, load_signal_bus_snapshot
from ui.charts import (
    plot_backtest_growth,
    plot_bl_prior_vs_posterior,
    plot_correlation_heatmap,
    plot_efficient_frontier,
    plot_ips_weights,
    plot_sensitivity_sharpe_heatmap,
    plot_sensitivity_weight_heatmap,
    plot_solver_horse_race_scatter,
    plot_solver_horse_race_weights,
    plot_underwater_drawdown,
    plot_weights_vs_risk_contribution,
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


def _load_ips_handoff() -> tuple[ConstraintSpec | None, str | None, str | None, float]:
    """Load ConstraintSpec from PostgreSQL if ?ips_version_id=<id> is present in query_params."""
    raw_id = st.query_params.get("ips_version_id")
    if not raw_id:
        return None, None, None, 1_000_000.0

    try:
        version_id = int(str(raw_id))
    except ValueError:
        st.warning(f"Invalid ips_version_id query parameter '{raw_id}'. Running in Standalone Sandbox.")
        return None, None, None, 1_000_000.0

    try:
        with get_session() as session:
            ips_ver = get_ips_version(session, version_id)
            if ips_ver is None:
                st.warning(f"IPS version #{version_id} was not found in PostgreSQL. Running in Standalone Sandbox.")
                return None, None, None, 1_000_000.0
            spec = ConstraintSpec.model_validate(ips_ver.compiled_constraints_json)
            prof = RRTTLLUProfile.model_validate(ips_ver.rrttllu_json)
            banner_title = f"{ips_ver.client.name} · IPS v{ips_ver.version_num}"
            banner_detail = ips_ver.client.persona_tag
            return spec, banner_title, banner_detail, float(prof.portfolio_value)
    except (DatabaseConfigError, SQLAlchemyError) as exc:
        st.warning(f"Could not load IPS version #{version_id} from PostgreSQL ({exc}).")
        return None, None, None, 1_000_000.0


def _resolve_method_enum(raw_method: str | None) -> SolverMethod:
    if raw_method in {m.value for m in SolverMethod}:
        return SolverMethod(raw_method)
    return SolverMethod.BL_MVO


def render_quant_sandbox() -> None:
    snapshot = load_signal_bus_snapshot()
    loaded_db_spec, db_banner_title, db_banner_detail, db_port_val = _load_ips_handoff()
    mandate_ctx = get_active_mandate_context()
    from_signal_bus = st.query_params.get("source") == "signal_bus"

    has_mandate_handoff = (loaded_db_spec is not None) or (mandate_ctx is not None)
    default_mode = "Mandate Mode" if has_mandate_handoff else "Standalone Sandbox"

    # --- Sidebar Mode Selector & Solver Controls ---
    with st.sidebar:
        st.header("Stage 3: Multi-Solver Controls")
        workspace_mode = st.radio(
            "Operating Mode",
            options=["Mandate Mode", "Standalone Sandbox"],
            index=0 if default_mode == "Mandate Mode" else 1,
            horizontal=True,
            key="stage3_operating_mode",
        )
        mandate_mode = workspace_mode == "Mandate Mode"

        if mandate_mode:
            if st.button("← Back to 2. Signal Bus", use_container_width=True):
                st.switch_page("pages/signal_bus.py")
            if st.button("← Back to 1. IPS Studio", use_container_width=True):
                st.switch_page("pages/ips_workbench.py")

        # Resolve Mandate spec, universe, and portfolio value when in Mandate Mode
        active_base_spec: ConstraintSpec | None = None
        mandate_title = "Freeform Quantitative Sandbox"
        mandate_subtitle = "Standalone Multi-Solver Mode"
        portfolio_value = 1_000_000.0
        default_tickers_list: list[str] = [t.strip() for t in DEFAULT_TICKERS.split(",")]
        default_method = SolverMethod.BL_MVO
        mandate_widget_key = "standalone"

        if mandate_mode:
            preset_names = [p.name for p in PERSONA_PRESETS]
            ctx_label = (
                f"Active Mandate ({mandate_ctx['client_name']})"
                if mandate_ctx and mandate_ctx.get("client_name")
                else None
            )
            selector_opts = ([ctx_label] if ctx_label else []) + [
                n for n in preset_names if not (mandate_ctx and n == mandate_ctx.get("client_name") and ctx_label)
            ]
            chosen_mandate = st.selectbox("Client Mandate", options=selector_opts, key="stage3_mandate_picker")
            mandate_widget_key = f"mandate_{chosen_mandate}"

            if ctx_label and chosen_mandate == ctx_label and mandate_ctx is not None:
                prof = RRTTLLUProfile.model_validate(mandate_ctx["profile_json"])
                active_base_spec = (
                    loaded_db_spec
                    if (loaded_db_spec is not None and not mandate_ctx.get("customized"))
                    else compile_ips_to_constraints(prof)[0]
                )
                mandate_title = db_banner_title or f"{mandate_ctx['client_name']} · IPS v{mandate_ctx.get('version_num', 1)}"
                mandate_subtitle = db_banner_detail or str(mandate_ctx.get("persona_tag", ""))
                portfolio_value = float(prof.portfolio_value) if loaded_db_spec is None else db_port_val
                default_method = _resolve_method_enum(active_base_spec.optimization_method)

                # Always build the balanced multi-asset universe so defensive/fixed-income/cash ETFs
                # and selected satellites are never sliced out alphabetically.
                funnel = evaluate_universe_funnel(
                    snapshot=snapshot,
                    eligible_asset_classes=prof.eligible_asset_classes,
                    eligible_markets=prof.eligible_markets,
                    min_factor_coverage_pct=prof.min_factor_coverage_pct,
                    credit_veto_tier=prof.credit_veto_tier,
                    excluded_tickers=prof.excluded_tickers,
                    max_satellite_holdings=prof.max_satellite_holdings,
                    satellite_sleeve_cap_pct=prof.satellite_sleeve_cap_pct,
                )
                balanced = select_mandate_solver_universe(funnel, max_assets=24)
                if len(balanced) >= 2:
                    default_tickers_list = balanced
                else:
                    handed_tickers = list(mandate_ctx.get("active_tickers", []))
                    default_tickers_list = (
                        handed_tickers[:24] if len(handed_tickers) >= 2 else list(active_base_spec.tickers)
                    )
            else:
                preset = get_preset_by_name(chosen_mandate) or PERSONA_PRESETS[0]
                prof = preset.profile
                active_base_spec, _ = compile_ips_to_constraints(prof)
                mandate_title = f"{preset.name} · Preset Policy"
                mandate_subtitle = preset.persona_tag
                portfolio_value = float(prof.portfolio_value)
                default_method = _resolve_method_enum(prof.optimization_method)
                funnel = evaluate_universe_funnel(
                    snapshot=snapshot,
                    eligible_asset_classes=prof.eligible_asset_classes,
                    eligible_markets=prof.eligible_markets,
                    min_factor_coverage_pct=prof.min_factor_coverage_pct,
                    credit_veto_tier=prof.credit_veto_tier,
                    excluded_tickers=prof.excluded_tickers,
                    max_satellite_holdings=prof.max_satellite_holdings,
                    satellite_sleeve_cap_pct=prof.satellite_sleeve_cap_pct,
                )
                balanced = select_mandate_solver_universe(funnel, max_assets=24)
                default_tickers_list = balanced if len(balanced) >= 2 else list(prof.investment_universe)

        # Solver Method Picker (all 6 discrete methods in SOLVER_REGISTRY)
        method_options = list(SolverMethod)
        selected_method = st.selectbox(
            "Active Optimization Method",
            options=method_options,
            index=method_options.index(default_method),
            format_func=lambda m: SOLVER_DISPLAY_NAMES[m],
            key=f"stage3_method_{mandate_widget_key}",
            help="Select any discrete solver from SOLVER_REGISTRY; compare all 6 in Tab 2.",
        )
        st.caption(SOLVER_SHORT_DESCRIPTIONS[selected_method])

        use_signal_views = st.toggle(
            "Use Live BigQuery Signal Bus Views",
            value=True,
            key=f"stage3_views_{mandate_widget_key}",
            help="Feeds live Macro, Equity, and Credit views into Black-Litterman for matching tickers.",
        )

        raw_tickers = st.text_area(
            "Active Ticker Universe",
            value=", ".join(default_tickers_list),
            height=92,
            key=f"stage3_tickers_{mandate_widget_key}",
            help="Core ETFs load from BigQuery Gold price cache; custom/single stocks fall back to yfinance.",
        )

        lookback_years = st.slider(
            "Lookback Window (Years)",
            min_value=1,
            max_value=10,
            value=int(active_base_spec.lookback_years) if active_base_spec else 5,
            step=1,
            key=f"stage3_lookback_{mandate_widget_key}",
        )

        c_rf, c_delta = st.columns(2)
        with c_rf:
            risk_free_pct = st.number_input(
                "Risk-Free (%)",
                min_value=0.0,
                max_value=15.0,
                value=round(active_base_spec.risk_free_rate * 100.0, 2) if active_base_spec else 4.25,
                step=0.25,
                format="%.2f",
                key=f"stage3_rf_{mandate_widget_key}",
            )
            risk_free_rate = risk_free_pct / 100.0
        with c_delta:
            default_delta = infer_risk_aversion_delta(active_base_spec) if active_base_spec else 2.5
            risk_aversion_delta = st.number_input(
                "Risk Aversion (δ)",
                min_value=0.5,
                max_value=10.0,
                value=float(default_delta),
                step=0.25,
                format="%.2f",
                key=f"stage3_delta_{mandate_widget_key}",
            )

        use_ledoit_wolf = st.checkbox(
            "Ledoit-Wolf Covariance Shrinkage",
            value=bool(active_base_spec.use_ledoit_wolf) if active_base_spec else True,
            key=f"stage3_lw_{mandate_widget_key}",
        )

        st.subheader("Position Bounds & Risk Caps")
        col_min, col_max = st.columns(2)
        with col_min:
            min_weight_pct = st.number_input(
                "Min Weight (%)",
                min_value=0.0,
                max_value=100.0,
                value=round(active_base_spec.default_min_weight * 100.0, 1) if active_base_spec else 0.0,
                step=1.0,
                format="%.1f",
                key=f"stage3_minw_{mandate_widget_key}",
            )
        with col_max:
            max_weight_pct = st.number_input(
                "Max Weight (%)",
                min_value=5.0,
                max_value=100.0,
                value=round(active_base_spec.default_max_weight * 100.0, 1) if active_base_spec else 40.0,
                step=5.0,
                format="%.1f",
                key=f"stage3_maxw_{mandate_widget_key}",
            )
        min_weight = min_weight_pct / 100.0
        max_weight = max_weight_pct / 100.0

        enable_vol_cap = st.checkbox(
            "Enforce Annualized Volatility Cap (SOCP)",
            value=(active_base_spec.max_volatility is not None) if active_base_spec else False,
            key=f"stage3_vol_on_{mandate_widget_key}",
        )
        vol_cap_val: float | None = None
        if enable_vol_cap:
            default_vc = round((active_base_spec.max_volatility or 0.16) * 100.0, 1) if active_base_spec else 16.0
            vol_cap_pct = st.slider(
                "Max Annualized Volatility (%)",
                min_value=4.0,
                max_value=35.0,
                value=min(max(default_vc, 4.0), 35.0),
                step=0.5,
                format="%.1f%%",
                key=f"stage3_vol_cap_{mandate_widget_key}",
            )
            vol_cap_val = vol_cap_pct / 100.0

        taa_budget_pct = st.slider(
            "TAA Tilt Budget (±%)",
            min_value=0.0,
            max_value=15.0,
            value=float(active_base_spec.taa_tilt_budget_pct) if active_base_spec else 10.0,
            step=1.0,
            format="±%.0f%%",
            key=f"stage3_taa_{mandate_widget_key}",
        )
        slippage_bps = st.slider(
            "Est. Slippage / Friction (bps)",
            min_value=0.0,
            max_value=50.0,
            value=float(active_base_spec.est_slippage_bps) if active_base_spec else 10.0,
            step=1.0,
            format="%.0f bps",
            key=f"stage3_slip_{mandate_widget_key}",
        )
        no_trade_buffer_pct = st.slider(
            "No-Trade Buffer (%)",
            min_value=0.0,
            max_value=3.0,
            value=float(active_base_spec.no_trade_buffer_pct) if active_base_spec else 0.5,
            step=0.25,
            format="%.2f%%",
            key=f"stage3_buf_{mandate_widget_key}",
        )

        # Frontier objective selector (for Tab 4 Efficient Frontier & Monte Carlo)
        frontier_objective = st.selectbox(
            "Frontier Reference Objective",
            options=["Max Sharpe", "Min Variance", "Target Return"],
            index=0,
        )
        target_return_placeholder = st.container()

    # --- Parse Tickers & Build Active ConstraintSpec ---
    try:
        tickers = parse_tickers(raw_tickers)
        if not mandate_mode:
            validate_weight_bounds(len(tickers), min_weight, max_weight)
    except (DataValidationError, OptimizationError) as exc:
        st.error(str(exc))
        st.stop()

    # Ensure feasible upper bound when large ticker list meets tight cap
    eff_max_weight = max(max_weight, min(1.0, (1.0 / max(len(tickers), 1)) + 0.02))
    if active_base_spec is not None:
        effective_spec = active_base_spec.model_copy(
            update={
                "tickers": tickers,
                "default_min_weight": min_weight,
                "default_max_weight": eff_max_weight,
                "max_volatility": vol_cap_val,
                "risk_free_rate": risk_free_rate,
                "lookback_years": lookback_years,
                "use_ledoit_wolf": use_ledoit_wolf,
                "taa_tilt_budget_pct": taa_budget_pct,
                "est_slippage_bps": slippage_bps,
                "no_trade_buffer_pct": no_trade_buffer_pct,
                "optimization_method": selected_method.value,
                "objective": frontier_objective,
            }
        )
    else:
        effective_spec = ConstraintSpec(
            tickers=tickers,
            default_min_weight=min_weight,
            default_max_weight=eff_max_weight,
            max_volatility=vol_cap_val,
            risk_free_rate=risk_free_rate,
            lookback_years=lookback_years,
            use_ledoit_wolf=use_ledoit_wolf,
            taa_tilt_budget_pct=taa_budget_pct,
            est_slippage_bps=slippage_bps,
            no_trade_buffer_pct=no_trade_buffer_pct,
            optimization_method=selected_method.value,
            objective=frontier_objective,
        )

    # --- 4-Stage Process Ribbon ---
    ribbon_summary = (
        f"{SOLVER_DISPLAY_NAMES[selected_method]} · {len(tickers)} assets"
        + (" · Live 4-Spoke Views" if use_signal_views else " · Views Off")
    )
    render_process_ribbon(
        active_stage=3,
        mandate_label=mandate_title if mandate_mode else "Standalone Sandbox",
        funnel_summary=ribbon_summary,
    )

    # --- Header & Mode Handoff Bar ---
    h_left, h_right = st.columns([3.8, 1.4])
    with h_left:
        st.title("3. Glass-Box Multi-Solver & Quantitative Optimizer")
        st.caption(
            f"**{mandate_title}** ({mandate_subtitle}) · "
            "Discrete 6-method solver registry (`cvxpy` CLARABEL / SCS) + Reverse MVO → Black-Litterman Signal Bridge."
        )
    with h_right:
        st.write("")
        if mandate_mode:
            if st.button("Switch to Standalone Sandbox", type="secondary", use_container_width=True):
                clear_handoff_tickers()
                st.query_params.clear()
                st.session_state["stage3_operating_mode"] = "Standalone Sandbox"
                st.rerun()
        else:
            if st.button("Open 1. IPS Studio →", type="secondary", use_container_width=True):
                st.switch_page("pages/ips_workbench.py")

    # --- Load Market Prices (BigQuery Gold ETF Cache + Live yfinance Fallback) ---
    with st.spinner("Loading market history (BigQuery Gold ETF cache + yfinance fallback)..."):
        try:
            bundle, full_history, source_map = load_market_data_with_sources(tuple(tickers), lookback_years)
        except DataValidationError as exc:
            st.error(str(exc))
            st.stop()

    if bundle.truncated:
        st.info(
            f"Requested {lookback_years}Y lookback, but overlapping history across all tickers "
            f"spans {bundle.actual_years:.1f} years "
            f"({bundle.start_date.strftime('%Y-%m-%d')} to {bundle.end_date.strftime('%Y-%m-%d')})."
        )

    bq_cnt = sum(1 for t in tickers if source_map.get(t) == "bigquery")
    yf_cnt = sum(1 for t in tickers if source_map.get(t) == "yfinance")
    if bq_cnt > 0 and yf_cnt > 0:
        data_badge = f"BigQuery ETF Cache ({bq_cnt}) + Live yfinance Fallback ({yf_cnt})"
    elif bq_cnt > 0:
        data_badge = f"BigQuery Gold ETF Cache ({bq_cnt}/{len(tickers)})"
    else:
        data_badge = f"Live yfinance Fallback ({yf_cnt}/{len(tickers)})"

    # --- Run Phase 2 Multi-Solver Horse Race & Primary Solver ---
    stats = compute_return_stats(bundle.asset_prices, use_ledoit_wolf=use_ledoit_wolf)
    asset_metadata = build_asset_metadata_from_snapshot(tickers, snapshot)
    policy_prior_w = build_policy_prior_weights(tickers, asset_metadata, effective_spec)
    active_snapshot = snapshot if use_signal_views else None

    opt_request = OptimizationRequest(
        tickers=tickers,
        asset_metadata=asset_metadata,
        returns_df=stats.daily_returns,
        risk_free_rate=risk_free_rate,
        spec=effective_spec,
        method=selected_method,
        signal_snapshot=active_snapshot,
        current_weights=policy_prior_w,
        policy_prior_weights=policy_prior_w,
        risk_aversion_delta=risk_aversion_delta,
    )

    horse_race = run_solver_horse_race(opt_request)
    primary_result = horse_race.results[selected_method.value]
    bl_result = horse_race.results[SolverMethod.BL_MVO.value]
    bl_diag = primary_result.bl_diagnostics or bl_result.bl_diagnostics

    # --- Backtest Primary Solver Allocation vs. SPY ---
    primary_weights_series = pd.Series(primary_result.weights).reindex(stats.tickers).fillna(0.0)
    spy_daily_returns = bundle.benchmark_prices.pct_change().dropna()
    port_daily_returns = compute_portfolio_daily_returns(stats.daily_returns, primary_weights_series)
    port_metrics = compute_metrics(port_daily_returns, spy_daily_returns, risk_free_rate)
    spy_metrics = compute_metrics(spy_daily_returns, spy_daily_returns, risk_free_rate)
    port_growth, port_dd = compute_growth_and_drawdown(port_daily_returns)
    spy_growth, spy_dd = compute_growth_and_drawdown(spy_daily_returns)

    # --- Executive KPI Strip ---
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Expected Return", f"{primary_result.expected_return:.2%}")
    k2.metric("Annualized Volatility", f"{primary_result.annualized_vol:.2%}")
    k3.metric("Sharpe Ratio", f"{primary_result.sharpe_ratio:.2f}")
    k4.metric(
        "Diversification (Eff. N)",
        f"{primary_result.effective_n:.1f}",
        delta=f"Max Wt {primary_result.max_weight:.1%}",
        delta_color="off",
    )
    k5.metric(
        "Turnover / Friction",
        f"{primary_result.turnover_one_way:.1%}",
        delta=f"{primary_result.est_friction_bps:.1f} bps est.",
        delta_color="off",
    )

    cov_label = (
        f"Ledoit-Wolf Shrinkage (δ={stats.shrinkage_delta:.2f})"
        if use_ledoit_wolf
        else "Sample Covariance"
    )
    st.caption(
        f"Active Solver: **{primary_result.display_name}** ({primary_result.solver_status}, {primary_result.solve_time_ms:.0f} ms) | "
        f"Estimator: **{cov_label}** | "
        f"Data Source: **`{data_badge}`** | "
        f"Sample: **{bundle.start_date.strftime('%Y-%m-%d')} → {bundle.end_date.strftime('%Y-%m-%d')}**"
    )

    # --- Five Crisp Analysis Tabs ---
    t_bridge, t_race, t_trade, t_frontier, t_backtest = st.tabs(
        [
            "1. Glass-Box Signal Bridge",
            "2. Solver Horse Race (6 Methods)",
            "3. Friction-Aware Trade Sheet & Constraints",
            "4. Efficient Frontier & Monte Carlo",
            "5. Backtest vs. SPY & Sensitivity",
        ]
    )

    # === TAB 1: GLASS-BOX SIGNAL BRIDGE (REVERSE MVO -> BL POSTERIOR) ===
    with t_bridge:
        if bl_diag is not None:
            st.plotly_chart(plot_bl_prior_vs_posterior(bl_diag), theme="streamlit", width="stretch")

            st.markdown(f"#### Active 4-Spoke Signal Views ({len(bl_diag.views)})")
            if bl_diag.views:
                view_rows = []
                for v in bl_diag.views:
                    t_label = " vs ".join(v.target_tickers) if len(v.target_tickers) > 1 else v.target_tickers[0]
                    primary_t = v.target_tickers[0]
                    pi_v = bl_diag.implied_returns_pi.get(primary_t, 0.0)
                    post_v = bl_diag.posterior_returns_mu.get(primary_t, pi_v)
                    tilt_bps = (
                        (v.expected_return_q_ann - (pi_v - bl_diag.implied_returns_pi.get(v.target_tickers[1], 0.0)))
                        if len(v.target_tickers) == 2
                        else (v.expected_return_q_ann - pi_v)
                    ) * 10_000.0
                    view_rows.append(
                        {
                            "ID": v.view_id,
                            "Spoke": v.source_spoke,
                            "Asset(s)": t_label,
                            "Raw Live Signal": v.raw_signal_summary,
                            "Prior Π": f"{pi_v:.2%}",
                            "Posterior μ_BL": f"{post_v:.2%}",
                            "View Tilt (bps)": f"{tilt_bps:+.0f} bps",
                            "Confidence": f"{v.confidence_pct:.0f}%",
                            "Rationale": v.rationale,
                        }
                    )
                st.dataframe(pd.DataFrame(view_rows), width="stretch", hide_index=True)
            else:
                reason = (
                    "TAA Tilt Budget is set to ±0% (pure policy equilibrium SAA)."
                    if taa_budget_pct <= 0.0
                    else (
                        "Live Signal Bus Views toggle is switched OFF."
                        if not use_signal_views
                        else "No matching active tickers had material signal tilts above threshold."
                    )
                )
                st.info(f"0 tactical views applied — Black-Litterman posterior collapses identically to Reverse MVO equilibrium (Π). {reason}")

        st.plotly_chart(plot_weights_vs_risk_contribution(primary_result), theme="streamlit", width="stretch")

    # === TAB 2: SOLVER HORSE RACE (ALL 6 METHODS SIDE-BY-SIDE) ===
    with t_race:
        st.caption(
            "All 6 discrete solvers evaluated simultaneously on the identical ticker universe, covariance estimator, "
            "and compiled IPS ConstraintSpec."
        )
        score_rows = [
            {
                "Method": row["Method"] + (" ★" if row["Key"] == selected_method.value else ""),
                "Expected Return": f"{row['Expected Return']:.2%}",
                "Volatility": f"{row['Volatility']:.2%}",
                "Sharpe": f"{row['Sharpe']:.2f}",
                "Effective N": f"{row['Effective N']:.1f}",
                "Max Weight": f"{row['Max Weight']:.1%}",
                "One-Way Turnover": f"{row['One-Way Turnover']:.1%}",
                "Est. Friction (bps)": f"{row['Est. Friction (bps)']:.1f}",
                "Constraint Status": row["Constraint Status"],
                "Solve (ms)": f"{row['Solve (ms)']:.0f}",
            }
            for row in horse_race.comparison_table
        ]
        st.dataframe(pd.DataFrame(score_rows), width="stretch", hide_index=True)

        st.plotly_chart(
            plot_solver_horse_race_scatter(horse_race, max_volatility_cap=effective_spec.max_volatility),
            theme="streamlit",
            width="stretch",
        )
        st.plotly_chart(plot_solver_horse_race_weights(horse_race), theme="streamlit", width="stretch")

    # === TAB 3: FRICTION-AWARE TRADE SHEET & CONSTRAINTS ===
    with t_trade:
        st.markdown(f"#### Constraint Enforcement Audit — {primary_result.display_name}")
        if primary_result.constraint_notes:
            note_rows = [
                {
                    "Constraint": n.constraint_name,
                    "Status": n.status,
                    "Detail": n.detail,
                }
                for n in primary_result.constraint_notes
            ]
            st.dataframe(pd.DataFrame(note_rows), width="stretch", hide_index=True)

        st.markdown("#### Policy SAA vs. Tactical Optimal Rebalance Blotter")
        trade_df = build_friction_trade_sheet(
            policy_weights=policy_prior_w,
            target_weights=primary_result.weights,
            no_trade_buffer_pct=no_trade_buffer_pct,
            est_slippage_bps=slippage_bps,
            portfolio_value=portfolio_value,
        )
        n_suppressed = int((trade_df["Action"] == "HOLD (In Buffer)").sum()) if not trade_df.empty else 0
        tot_cost_bps = float(trade_df["Est. Slippage (bps)"].sum()) if not trade_df.empty else 0.0
        tot_cost_usd = float(trade_df["Est. Slippage ($)"].sum()) if not trade_df.empty else 0.0
        exec_turnover = float(0.5 * trade_df["Executed Shift %"].abs().sum()) if not trade_df.empty else 0.0

        tk1, tk2, tk3, tk4 = st.columns(4)
        tk1.metric("Mandate Portfolio Value", f"${portfolio_value:,.0f}")
        tk2.metric("Post-Buffer Turnover", f"{exec_turnover:.2%}")
        tk3.metric("Trades Filtered by Buffer", f"{n_suppressed} / {len(trade_df)}")
        tk4.metric("Total Est. Slippage", f"{tot_cost_bps:.1f} bps", delta=f"${tot_cost_usd:,.0f}", delta_color="off")

        if not trade_df.empty:
            disp_trade = pd.DataFrame(
                {
                    "Ticker": trade_df["Ticker"],
                    "Policy SAA %": trade_df["Policy SAA %"].map(lambda v: f"{v:.2%}"),
                    "Optimal Target %": trade_df["Optimal Target %"].map(lambda v: f"{v:.2%}"),
                    "Raw Shift": trade_df["Raw Shift %"].map(lambda v: f"{v:+.2%}"),
                    "Action": trade_df["Action"],
                    "Executed Shift": trade_df["Executed Shift %"].map(lambda v: f"{v:+.2%}"),
                    "Trade ($)": trade_df["Trade Notional ($)"].map(lambda v: f"${v:,.0f}" if v > 0 else "—"),
                    "Est. Slippage": trade_df["Est. Slippage (bps)"].map(lambda v: f"{v:.2f} bps" if v > 0 else "—"),
                }
            )
            st.dataframe(disp_trade, width="stretch", hide_index=True)

        # --- Stage 3 -> Stage 4 Institutional Commit Bridge ---
        if mandate_mode:
            st.divider()
            with st.container(border=True):
                st.markdown("#### Commit Decision to Stage 4 Ledger (Governance & Shadow NAV)")
                st.caption(
                    "Freeze today's 4-spoke Signal Bus snapshot, Policy SAA, Pure System Optimal, and Approved "
                    "weights into the immutable PostgreSQL Decision Journal."
                )
                commit_mode = st.radio(
                    "Approval Path",
                    options=[
                        "Approve Pure System Optimal (0% Override)",
                        "Apply Discretionary Override (Written Thesis Required)",
                    ],
                    horizontal=True,
                    key=f"stage3_commit_mode_{mandate_widget_key}",
                )

                approved_weights_commit = dict(primary_result.weights)
                override_thesis_input = ""

                if commit_mode.startswith("Apply Discretionary"):
                    edit_seed = pd.DataFrame(
                        [
                            {
                                "Ticker": t,
                                "Policy SAA %": round(policy_prior_w.get(t, 0.0) * 100.0, 2),
                                "Pure System %": round(primary_result.weights.get(t, 0.0) * 100.0, 2),
                                "Approved %": round(primary_result.weights.get(t, 0.0) * 100.0, 2),
                            }
                            for t in tickers
                        ]
                    )
                    edited_df = st.data_editor(
                        edit_seed,
                        disabled=["Ticker", "Policy SAA %", "Pure System %"],
                        hide_index=True,
                        width="stretch",
                        key=f"stage3_override_editor_{mandate_widget_key}",
                    )
                    raw_app_sum = float(edited_df["Approved %"].sum())
                    if raw_app_sum > 1e-6:
                        approved_weights_commit = {
                            str(row["Ticker"]): float(row["Approved %"]) / raw_app_sum
                            for _, row in edited_df.iterrows()
                        }
                    if abs(raw_app_sum - 100.0) > 0.25:
                        st.caption(f"Edited weights sum to {raw_app_sum:.2f}% — will auto-normalize to 100.0% on commit.")
                    override_thesis_input = st.text_area(
                        "Mandatory Override Thesis (Fiduciary Audit Log)",
                        placeholder="Explain the macro, tax, liquidity, or conviction rationale for overriding Pure System Optimal...",
                        height=72,
                        key=f"stage3_override_thesis_{mandate_widget_key}",
                    )

                live_l1_delta = compute_override_l1_delta(primary_result.weights, approved_weights_commit)
                needs_thesis = live_l1_delta > OVERRIDE_THRESHOLD_L1
                cm1, cm2 = st.columns([2.2, 1.4])
                with cm1:
                    st.caption(
                        f"One-Way Override Δ vs. Pure System: **{live_l1_delta:.2%}** "
                        + ("(Override Flag = TRUE — Thesis Required)" if needs_thesis else "(Within 0.5% Pure System Alignment)")
                    )
                with cm2:
                    c_btn1, c_btn2 = st.columns(2)
                    with c_btn1:
                        do_commit = st.button(
                            "Commit Decision",
                            type="primary",
                            use_container_width=True,
                            key=f"stage3_commit_btn_{mandate_widget_key}",
                        )
                    with c_btn2:
                        if st.button(
                            "Open Stage 4 →",
                            type="secondary",
                            use_container_width=True,
                            key=f"stage3_open_ledger_{mandate_widget_key}",
                        ):
                            st.switch_page("pages/decision_ledger.py")

                if do_commit:
                    try:
                        # Resolve DB client_id and ips_version_id from context or client name lookup.
                        target_name = mandate_title.split("·")[0].strip()
                        with get_session() as s:
                            db_clients = list_clients(s)
                            matched = next(
                                (c for c in db_clients if c.name.lower() == target_name.lower()),
                                db_clients[0] if db_clients else None,
                            )
                            if matched is None:
                                raise ValueError("No client record found in PostgreSQL to attach this decision.")
                            vers = list_ips_versions(s, matched.id)
                            if not vers:
                                raise ValueError(f"Client '{matched.name}' has no IPS version in PostgreSQL.")

                            frozen_summary = {
                                "source_mode": snapshot.source_mode,
                                "total_bus_assets": snapshot.total_bus_assets,
                                "solver_method": selected_method.value,
                                "top_views": [
                                    f"{' vs '.join(v.target_tickers)} ({v.source_spoke}): {v.raw_signal_summary}"
                                    for v in (bl_diag.views[:6] if bl_diag else [])
                                ],
                            }
                            proposal = DecisionProposal(
                                client_id=matched.id,
                                ips_version_id=vers[0].id,
                                decision_date=bundle.end_date.date(),
                                solver_method=selected_method.value,
                                portfolio_value_usd=portfolio_value,
                                policy_saa_weights=policy_prior_w,
                                system_optimal_weights=primary_result.weights,
                                approved_weights=approved_weights_commit,
                                est_slippage_bps=slippage_bps,
                                no_trade_buffer_pct=no_trade_buffer_pct,
                                signal_as_of_date=snapshot.latest_as_of_date,
                                signal_snapshot_summary=frozen_summary,
                                override_thesis=override_thesis_input,
                            )
                            rec, nav_metrics = commit_decision(
                                session=s,
                                proposal=proposal,
                                price_history_df=full_history[tickers],
                                spy_series=full_history["SPY"] if "SPY" in full_history.columns else bundle.benchmark_prices,
                            )
                        st.success(
                            f"Committed Decision `{rec.id[:8]}` for **{matched.name}** "
                            f"(Override: {'YES' if rec.override_flag else 'NO'}, Friction: {rec.est_friction_bps:.1f} bps, "
                            f"Total Active Alpha: {nav_metrics.total_active_alpha_bps:+.0f} bps)."
                        )
                    except (ValueError, DatabaseConfigError, SQLAlchemyError) as commit_exc:
                        st.error(f"Could not commit decision: {commit_exc}")

    # === TAB 4: EFFICIENT FRONTIER, MONTE CARLO & CORRELATION (PRESERVED + UNCONSTRAINED FALLBACK) ===
    with t_frontier:
        frontier_spec = effective_spec if mandate_mode else None
        constrained_fallback_msg: str | None = None
        try:
            gmv = optimize_min_variance(stats, risk_free_rate, min_weight, eff_max_weight, spec=frontier_spec)
            tangency = optimize_max_sharpe(stats, risk_free_rate, min_weight, eff_max_weight, spec=frontier_spec)
        except OptimizationError as fr_exc:
            # Gracefully fall back to the unconstrained frontier while notifying the user why.
            constrained_fallback_msg = str(fr_exc)
            frontier_spec = None
            gmv = optimize_min_variance(stats, risk_free_rate, min_weight, eff_max_weight, spec=None)
            tangency = optimize_max_sharpe(stats, risk_free_rate, min_weight, eff_max_weight, spec=None)

        if constrained_fallback_msg:
            st.info(
                f"Constrained frontier could not be solved on this custom basket ({constrained_fallback_msg}). "
                "Displaying the unconstrained Efficient Frontier and Monte Carlo cloud alongside the active solver."
            )

        equal_weight = compute_equal_weight_portfolio(stats, risk_free_rate)
        min_f_ret, max_f_ret = get_feasible_return_range(
            stats, min_weight, eff_max_weight, spec=frontier_spec
        )

        if frontier_objective == "Max Sharpe":
            ref_port = tangency
        elif frontier_objective == "Min Variance":
            ref_port = gmv
        else:
            lo_r = gmv.expected_return
            hi_r = max(max_f_ret, lo_r)
            min_p, max_p = round(lo_r * 100.0, 2), round(hi_r * 100.0, 2)
            with target_return_placeholder:
                if max_p <= min_p:
                    t_ret = lo_r
                else:
                    def_p = min(max(round(tangency.expected_return * 100.0, 2), min_p), max_p)
                    t_ret = st.slider("Target Annual Return (%)", min_p, max_p, def_p, 0.10, format="%.2f%%") / 100.0
            ref_port = optimize_target_return(
                stats, min(max(t_ret, min_f_ret), max_f_ret), risk_free_rate, min_weight, eff_max_weight, spec=frontier_spec
            )

        frontier_df = compute_efficient_frontier(
            stats, risk_free_rate, min_weight, eff_max_weight, n_points=FRONTIER_POINTS, spec=frontier_spec
        )
        unconstrained_df = (
            compute_efficient_frontier(stats, risk_free_rate, 0.0, 1.0, n_points=FRONTIER_POINTS, spec=None)
            if frontier_spec is not None
            else None
        )
        mc_df = run_monte_carlo(
            stats, risk_free_rate, min_weight, eff_max_weight, n_portfolios=DEFAULT_MC_PORTFOLIOS, spec=frontier_spec
        )

        show_full_tail = False
        if effective_spec.max_volatility is not None and frontier_spec is not None:
            show_full_tail = st.toggle("Show full unconstrained tail", value=False)

        frontier_fig = plot_efficient_frontier(
            mc_df=mc_df,
            frontier_df=frontier_df,
            tangency=tangency,
            gmv=gmv,
            equal_weight=equal_weight,
            risk_free_rate=risk_free_rate,
            selected_portfolio=ref_port,
            unconstrained_frontier_df=unconstrained_df,
            max_volatility_cap=effective_spec.max_volatility if frontier_spec is not None else None,
            show_full_unconstrained_tail=show_full_tail,
            active_solver_result=primary_result,
        )
        st.plotly_chart(frontier_fig, theme="streamlit", width="stretch")

        c_l, c_r = st.columns(2)
        with c_l:
            st.plotly_chart(
                plot_ips_weights(
                    weights=primary_weights_series,
                    min_weight=min_weight,
                    max_weight=eff_max_weight,
                    title=f"Optimal Weights ({primary_result.display_name})",
                ),
                theme="streamlit",
                width="stretch",
            )
        with c_r:
            st.plotly_chart(plot_correlation_heatmap(stats.corr_matrix), theme="streamlit", width="stretch")

        summary_ports = [tangency, gmv, equal_weight]
        if ref_port.name == "Target Return":
            summary_ports.insert(0, ref_port)
        st.dataframe(_build_portfolio_summary_table(summary_ports), width="stretch", hide_index=True)

    # === TAB 5: BACKTEST VS. SPY, REGIMES & SENSITIVITY (PRESERVED) ===
    with t_backtest:
        st.subheader(f"Institutional Performance Scorecard — {primary_result.display_name}")
        scorecard = build_metrics_comparison_table(
            portfolio_metrics=port_metrics,
            spy_metrics=spy_metrics,
            portfolio_label=primary_result.display_name,
        )
        st.dataframe(scorecard, width="stretch", hide_index=True)

        st.plotly_chart(
            plot_backtest_growth(port_growth, spy_growth, portfolio_label=primary_result.display_name),
            theme="streamlit",
            width="stretch",
        )
        st.plotly_chart(
            plot_underwater_drawdown(port_dd, spy_dd, portfolio_label=primary_result.display_name),
            theme="streamlit",
            width="stretch",
        )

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

        st.divider()
        st.subheader("Lookback × Risk-Free Rate Sensitivity Analysis")
        try:
            validate_weight_bounds(len(tickers), min_weight, eff_max_weight)
            sensitivity = compute_sensitivity_grid(
                history=full_history,
                tickers=tuple(tickers),
                min_weight=min_weight,
                max_weight=eff_max_weight,
                current_rf=risk_free_rate,
                use_ledoit_wolf=use_ledoit_wolf,
            )
            st.plotly_chart(plot_sensitivity_sharpe_heatmap(sensitivity), theme="streamlit", width="stretch")
            top_t = primary_weights_series.idxmax()
            picked_t = st.selectbox(
                "Inspect Optimal Weight Shift for Asset",
                options=tickers,
                index=tickers.index(top_t) if top_t in tickers else 0,
            )
            st.plotly_chart(plot_sensitivity_weight_heatmap(sensitivity, ticker=picked_t), theme="streamlit", width="stretch")
        except OptimizationError as sens_exc:
            st.info(f"Sensitivity grid skipped under current bounds: {sens_exc}")


render_quant_sandbox()
