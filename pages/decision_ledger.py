"""Stage 4: Decision Journal, Override Governance & 3-Curve Shadow NAV Ledger (route '/ledger')."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from core.engine.data import BENCHMARK_TICKER
from core.ledger.contracts import ShadowNavMetrics
from core.ledger.service import (
    _build_showcase_schedules,
    recompute_client_shadow_nav,
    seed_demo_decision_histories,
)
from core.ledger.simulator import (
    OVERRIDE_THRESHOLD_L1,
    compute_override_l1_delta,
    generate_paper_trades,
    simulate_three_curve_shadow_nav,
)
from core.solver.contracts import SOLVER_DISPLAY_NAMES, SolverMethod
from db.repository import (
    get_shadow_nav_series,
    list_clients,
    list_decisions_for_client,
    list_paper_trades_for_client,
)
from db.seed import seed_database
from db.session import DatabaseConfigError, get_session
from ui.cache import fetch_price_history
from ui.charts import (
    plot_alpha_attribution_waterfall,
    plot_shadow_drawdowns,
    plot_shadow_nav_curves,
)
from ui.components import get_active_mandate_context, render_process_ribbon


def _method_label(code: str) -> str:
    try:
        return SOLVER_DISPLAY_NAMES[SolverMethod(code)]
    except ValueError:
        return code


def _compute_metrics_from_nav_df(
    nav_df: pd.DataFrame,
    decision_count: int,
    override_count: int,
) -> ShadowNavMetrics:
    if nav_df.empty:
        return ShadowNavMetrics(decision_count=decision_count, override_count=override_count)

    def _mdd(vals: pd.Series) -> float:
        arr = vals.to_numpy(dtype=float)
        if len(arr) < 2:
            return 0.0
        peaks = pd.Series(arr).cummax().to_numpy(dtype=float)
        return float((arr / peaks - 1.0).min())

    pol_ret = float(nav_df["policy_saa_nav"].iloc[-1] / nav_df["policy_saa_nav"].iloc[0] - 1.0)
    sys_ret = float(nav_df["pure_system_nav"].iloc[-1] / nav_df["pure_system_nav"].iloc[0] - 1.0)
    disc_ret = float(nav_df["discretionary_nav"].iloc[-1] / nav_df["discretionary_nav"].iloc[0] - 1.0)
    spy_ret = float(nav_df["benchmark_spy_nav"].iloc[-1] / nav_df["benchmark_spy_nav"].iloc[0] - 1.0)

    sys_alpha = (sys_ret - pol_ret) * 10_000.0
    hum_alpha = (disc_ret - sys_ret) * 10_000.0
    tot_alpha = sys_alpha + hum_alpha

    return ShadowNavMetrics(
        start_date=pd.to_datetime(nav_df["nav_date"].iloc[0]).date(),
        end_date=pd.to_datetime(nav_df["nav_date"].iloc[-1]).date(),
        trading_days=len(nav_df),
        policy_saa_return_pct=pol_ret,
        pure_system_return_pct=sys_ret,
        discretionary_return_pct=disc_ret,
        spy_return_pct=spy_ret,
        system_signal_alpha_bps=round(sys_alpha, 2),
        human_override_alpha_bps=round(hum_alpha, 2),
        total_active_alpha_bps=round(tot_alpha, 2),
        policy_max_dd_pct=_mdd(nav_df["policy_saa_nav"]),
        system_max_dd_pct=_mdd(nav_df["pure_system_nav"]),
        discretionary_max_dd_pct=_mdd(nav_df["discretionary_nav"]),
        spy_max_dd_pct=_mdd(nav_df["benchmark_spy_nav"]),
        cum_system_friction_bps=float(nav_df["cum_system_friction_bps"].iloc[-1]),
        cum_discretionary_friction_bps=float(nav_df["cum_discretionary_friction_bps"].iloc[-1]),
        override_count=override_count,
        decision_count=decision_count,
    )


def _offline_preview_data(client_name: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], pd.DataFrame, ShadowNavMetrics]:
    """Compute in-memory showcase replay when PostgreSQL OLTP is unavailable (e.g., offline tests)."""
    schedules = _build_showcase_schedules()
    checkpoints = schedules.get(client_name) or next(iter(schedules.values()))
    tickers: set[str] = {BENCHMARK_TICKER}
    for cp in checkpoints:
        tickers.update(cp["policy_saa"].keys())
        tickers.update(cp["pure_system"].keys())
        tickers.update(cp["approved"].keys())

    prices_df = fetch_price_history(tuple(sorted(tickers)), max_years=3)
    spy_s = prices_df[BENCHMARK_TICKER] if BENCHMARK_TICKER in prices_df.columns else prices_df.iloc[:, 0]

    decs: list[dict[str, Any]] = []
    all_trades: list[dict[str, Any]] = []
    prev_w: dict[str, float] | None = None
    for idx, cp in enumerate(checkpoints, start=1):
        dec_id = f"preview-{idx:02d}"
        l1 = compute_override_l1_delta(cp["pure_system"], cp["approved"])
        ov = l1 > OVERRIDE_THRESHOLD_L1
        trs = generate_paper_trades(
            prior_weights=prev_w or cp["policy_saa"],
            approved_weights=cp["approved"],
            portfolio_value_usd=cp["portfolio_value_usd"],
            slippage_bps=cp["slippage_bps"],
            no_trade_buffer_pct=0.5,
            trade_date=cp["decision_date"],
        )
        for tr in trs:
            row = tr.model_dump()
            row["decision_id"] = dec_id
            all_trades.append(row)
        decs.append(
            {
                "id": dec_id,
                "decision_date": cp["decision_date"],
                "solver_method": cp["solver_method"],
                "signal_as_of_date": cp["signal_as_of_date"],
                "signal_snapshot_json": cp["signal_snapshot_summary"],
                "policy_saa_weights_json": cp["policy_saa"],
                "system_optimal_weights_json": cp["pure_system"],
                "approved_weights_json": cp["approved"],
                "override_flag": ov,
                "override_l1_delta": l1,
                "override_thesis": cp["override_thesis"],
                "est_friction_bps": round(sum(tr.est_slippage_bps for tr in trs), 2),
                "portfolio_value_usd": cp["portfolio_value_usd"],
            }
        )
        prev_w = cp["approved"]

    nav_df, metrics = simulate_three_curve_shadow_nav(
        decisions=decs,
        price_history_df=prices_df,
        spy_series=spy_s,
        initial_nav=100.0,
        slippage_bps=checkpoints[-1]["slippage_bps"],
    )
    decs.reverse()  # newest first for journal table
    return decs, all_trades, nav_df, metrics


def render_decision_ledger_page() -> None:
    ctx = get_active_mandate_context()
    db_available = True
    db_error_msg: str | None = None
    clients: list[Any] = []

    try:
        with get_session() as session:
            clients = list_clients(session)
            if not clients:
                seed_database()
                clients = list_clients(session)
            # Idempotently seed 4-quarter historical showcase decisions on startup if absent.
            seed_demo_decision_histories(
                session,
                price_fetcher=lambda tkrs, yrs: fetch_price_history(tkrs, max_years=yrs),
            )
    except (DatabaseConfigError, SQLAlchemyError) as exc:
        db_available = False
        db_error_msg = str(exc)

    # --- Sidebar Client Selector & Navigation ---
    selected_client_id: int | None = None
    selected_client_name = "Maya Chen"
    selected_persona_tag = "Early-Career US Tech Accumulator"

    with st.sidebar:
        st.header("Stage 4: Decision Ledger")
        if db_available and clients:
            # Prefer active Stage 1-3 client if present in DB, otherwise Maya Chen
            preferred_name = (ctx or {}).get("client_name") or "Maya Chen"
            client_ids = [c.id for c in clients]
            client_map = {c.id: c for c in clients}
            default_idx = next(
                (i for i, c in enumerate(clients) if c.name.lower() == str(preferred_name).lower()),
                0,
            )
            selected_client_id = st.selectbox(
                "Active Client Ledger",
                options=client_ids,
                index=default_idx,
                format_func=lambda cid: f"{client_map[cid].name} — {client_map[cid].persona_tag}",
            )
            selected_client_name = client_map[selected_client_id].name
            selected_persona_tag = client_map[selected_client_id].persona_tag
        else:
            showcase_names = list(_build_showcase_schedules().keys())
            preferred_name = (ctx or {}).get("client_name") or showcase_names[0]
            default_idx = showcase_names.index(preferred_name) if preferred_name in showcase_names else 0
            selected_client_name = st.selectbox("Showcase Ledger (Offline Preview)", options=showcase_names, index=default_idx)
            selected_persona_tag = "Historical Showcase Replay"

        st.divider()
        if st.button("← Back to 3. Quant Optimizer", use_container_width=True):
            st.switch_page("pages/quant_sandbox.py")
        if st.button("← Back to 1. IPS Studio", use_container_width=True):
            st.switch_page("pages/ips_workbench.py")

    # --- Load Decision Records, Paper Trades & 3-Curve Shadow NAV ---
    decisions_dicts: list[dict[str, Any]] = []
    trades_dicts: list[dict[str, Any]] = []
    nav_df = pd.DataFrame()
    metrics = ShadowNavMetrics()

    if db_available and selected_client_id is not None:
        with get_session() as session:
            db_decs = list_decisions_for_client(session, selected_client_id)
            db_trades = list_paper_trades_for_client(session, selected_client_id)
            db_nav = get_shadow_nav_series(session, selected_client_id)

            decisions_dicts = [
                {
                    "id": d.id,
                    "decision_date": d.decision_date,
                    "solver_method": d.solver_method,
                    "signal_as_of_date": d.signal_as_of_date,
                    "signal_snapshot_json": d.signal_snapshot_json,
                    "policy_saa_weights_json": d.policy_saa_weights_json,
                    "system_optimal_weights_json": d.system_optimal_weights_json,
                    "approved_weights_json": d.approved_weights_json,
                    "override_flag": d.override_flag,
                    "override_l1_delta": d.override_l1_delta,
                    "override_thesis": d.override_thesis,
                    "est_friction_bps": d.est_friction_bps,
                    "portfolio_value_usd": d.portfolio_value_usd,
                }
                for d in db_decs
            ]
            trades_dicts = [
                {
                    "decision_id": tr.decision_id,
                    "trade_date": tr.trade_date,
                    "ticker": tr.ticker,
                    "action": tr.action,
                    "prior_weight": tr.prior_weight,
                    "target_weight": tr.target_weight,
                    "delta_weight": tr.delta_weight,
                    "notional_usd": tr.notional_usd,
                    "exec_price": tr.exec_price,
                    "est_slippage_bps": tr.est_slippage_bps,
                }
                for tr in db_trades
            ]
            if db_nav:
                nav_df = pd.DataFrame(
                    [
                        {
                            "nav_date": p.nav_date,
                            "policy_saa_nav": p.policy_saa_nav,
                            "pure_system_nav": p.pure_system_nav,
                            "discretionary_nav": p.discretionary_nav,
                            "benchmark_spy_nav": p.benchmark_spy_nav,
                            "active_decision_id": p.active_decision_id,
                            "cum_system_friction_bps": p.cum_system_friction_bps,
                            "cum_discretionary_friction_bps": p.cum_discretionary_friction_bps,
                        }
                        for p in db_nav
                    ]
                )
            override_cnt = sum(1 for d in decisions_dicts if d["override_flag"])
            metrics = _compute_metrics_from_nav_df(nav_df, len(decisions_dicts), override_cnt)
    else:
        decisions_dicts, trades_dicts, nav_df, metrics = _offline_preview_data(selected_client_name)

    # --- 4-Stage Process Ribbon ---
    ribbon_summary = (
        f"{metrics.decision_count} Decisions · {metrics.override_count} Overrides · "
        f"Total Active Alpha {metrics.total_active_alpha_bps:+.0f} bps"
        if metrics.decision_count > 0
        else "No committed decisions yet"
    )
    render_process_ribbon(
        active_stage=4,
        mandate_label=f"{selected_client_name} · Decision Ledger",
        funnel_summary=ribbon_summary,
    )

    if not db_available:
        st.warning(
            f"PostgreSQL OLTP not connected ({db_error_msg}). Displaying live in-memory 3-Curve Shadow NAV preview."
        )

    # --- Top Header & Mark-to-Market Refresh ---
    h_l, h_r = st.columns([3.6, 1.4])
    with h_l:
        st.title("4. Decision Journal & 3-Curve Shadow NAV Ledger")
        st.caption(
            f"**{selected_client_name}** ({selected_persona_tag}) · "
            "Immutable override governance audit trail decomposing Total Active Alpha = System Signal Alpha + Human Override Alpha."
        )
    with h_r:
        st.write("")
        if db_available and selected_client_id is not None and decisions_dicts:
            if st.button("Refresh Mark-to-Market NAV", type="secondary", use_container_width=True):
                all_tkrs: set[str] = {BENCHMARK_TICKER}
                for d in decisions_dicts:
                    all_tkrs.update(d["policy_saa_weights_json"].keys())
                    all_tkrs.update(d["system_optimal_weights_json"].keys())
                    all_tkrs.update(d["approved_weights_json"].keys())
                px = fetch_price_history(tuple(sorted(all_tkrs)), max_years=3)
                spy_s = px[BENCHMARK_TICKER] if BENCHMARK_TICKER in px.columns else px.iloc[:, 0]
                with get_session() as s:
                    recompute_client_shadow_nav(s, selected_client_id, px, spy_s)
                st.success("Refreshed 3-Curve Shadow NAV through latest market close.")
                st.rerun()

    if not decisions_dicts:
        st.info(
            f"**{selected_client_name}** has no committed decisions in the ledger yet. "
            "Open Stage 3 (`3. Quant Optimizer` → Tab 3) to commit a Pure System or Discretionary decision."
        )
        if st.button("Go to Stage 3: Commit First Decision →", type="primary"):
            st.switch_page("pages/quant_sandbox.py")
        return

    # --- 4 Hero KPI Cards ---
    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "Discretionary Return",
        f"{metrics.discretionary_return_pct:+.2%}",
        delta=f"Policy SAA {metrics.policy_saa_return_pct:+.2%} · SPY {metrics.spy_return_pct:+.2%}",
        delta_color="off",
    )
    k2.metric(
        "System Signal Alpha",
        f"{metrics.system_signal_alpha_bps:+.0f} bps",
        delta="Pure System vs. Policy SAA",
        delta_color="normal" if metrics.system_signal_alpha_bps >= 0 else "inverse",
    )
    k3.metric(
        "Human Override Alpha",
        f"{metrics.human_override_alpha_bps:+.0f} bps",
        delta=f"{metrics.override_count} override(s) vs. Pure System",
        delta_color="normal" if metrics.human_override_alpha_bps >= 0 else "inverse",
    )
    k4.metric(
        "Cumulative Friction & Runs",
        f"{metrics.cum_discretionary_friction_bps:.1f} bps",
        delta=f"{metrics.decision_count} decisions · {metrics.trading_days} trading days",
        delta_color="off",
    )

    # --- Three Institutional Ledger Tabs ---
    t_nav, t_journal, t_trades = st.tabs(
        [
            "1. 3-Curve Shadow NAV & Alpha Attribution",
            "2. Decision Journal & Override Audit",
            "3. Paper Trade Execution Blotter",
        ]
    )

    # === TAB 1: 3-CURVE SHADOW NAV & ALPHA ATTRIBUTION ===
    with t_nav:
        checkpoints = [
            (
                d["decision_date"].isoformat() if isinstance(d["decision_date"], date) else str(d["decision_date"]),
                bool(d["override_flag"]),
            )
            for d in decisions_dicts
        ]
        st.plotly_chart(
            plot_shadow_nav_curves(nav_df, decision_checkpoints=checkpoints),
            theme="streamlit",
            width="stretch",
        )

        a_l, a_r = st.columns([1.15, 1.0])
        with a_l:
            st.plotly_chart(
                plot_alpha_attribution_waterfall(metrics),
                theme="streamlit",
                width="stretch",
            )
        with a_r:
            st.markdown("#### Replay Performance & Risk Scorecard")
            score_df = pd.DataFrame(
                [
                    {
                        "Track": "Policy SAA (Strategic Baseline)",
                        "Cumulative Return": f"{metrics.policy_saa_return_pct:+.2%}",
                        "Max Drawdown": f"{metrics.policy_max_dd_pct:.2%}",
                        "Active Alpha": "0 bps",
                        "Cum. Friction": "0.0 bps",
                    },
                    {
                        "Track": "Pure System (Signal Bus Optimal)",
                        "Cumulative Return": f"{metrics.pure_system_return_pct:+.2%}",
                        "Max Drawdown": f"{metrics.system_max_dd_pct:.2%}",
                        "Active Alpha": f"{metrics.system_signal_alpha_bps:+.0f} bps",
                        "Cum. Friction": f"{metrics.cum_system_friction_bps:.1f} bps",
                    },
                    {
                        "Track": "Discretionary / Approved (Actual)",
                        "Cumulative Return": f"{metrics.discretionary_return_pct:+.2%}",
                        "Max Drawdown": f"{metrics.discretionary_max_dd_pct:.2%}",
                        "Active Alpha": f"{metrics.total_active_alpha_bps:+.0f} bps",
                        "Cum. Friction": f"{metrics.cum_discretionary_friction_bps:.1f} bps",
                    },
                    {
                        "Track": "SPY Benchmark",
                        "Cumulative Return": f"{metrics.spy_return_pct:+.2%}",
                        "Max Drawdown": f"{metrics.spy_max_dd_pct:.2%}",
                        "Active Alpha": "—",
                        "Cum. Friction": "—",
                    },
                ]
            )
            st.dataframe(score_df, width="stretch", hide_index=True)
            st.caption(
                f"Replay window: **{metrics.start_date} → {metrics.end_date}** ({metrics.trading_days} trading days). "
                "Identity: `Total Active Alpha = System Signal Alpha + Human Override Alpha`."
            )

        st.plotly_chart(plot_shadow_drawdowns(nav_df), theme="streamlit", width="stretch")

    # === TAB 2: DECISION JOURNAL & POINT-IN-TIME INSPECTOR ===
    with t_journal:
        st.markdown("#### Immutable Decision Journal")
        j_df = pd.DataFrame(
            [
                {
                    "Decision Date": str(d["decision_date"]),
                    "ID": str(d["id"])[:8],
                    "Solver": _method_label(d["solver_method"]),
                    "Signal As-Of": str(d["signal_as_of_date"] or "—"),
                    "Override?": "OVERRIDE" if d["override_flag"] else "PURE SYSTEM",
                    "Override L1 Δ": f"{float(d['override_l1_delta']):.2%}",
                    "Friction (bps)": f"{float(d['est_friction_bps']):.1f}",
                    "Portfolio ($)": f"${float(d['portfolio_value_usd']):,.0f}",
                    "PM Override Thesis": d["override_thesis"] or "Approved Pure System Optimal weights",
                }
                for d in decisions_dicts
            ]
        )
        st.dataframe(j_df, width="stretch", hide_index=True)

        st.divider()
        st.markdown("#### Point-in-Time Decision Inspector")
        dec_labels = {
            d["id"]: (
                f"{d['decision_date']} · {_method_label(d['solver_method'])} · "
                + ("OVERRIDE" if d["override_flag"] else "PURE SYSTEM")
                + f" ({str(d['id'])[:8]})"
            )
            for d in decisions_dicts
        }
        inspected_id = st.selectbox(
            "Select Committed Decision to Audit",
            options=list(dec_labels.keys()),
            format_func=lambda did: dec_labels[did],
        )
        inspected = next(d for d in decisions_dicts if d["id"] == inspected_id)

        ins_l, ins_r = st.columns([1.25, 1.0])
        with ins_l:
            st.markdown("**Policy SAA vs. Pure System vs. Approved Weights**")
            all_t = sorted(
                set(inspected["policy_saa_weights_json"])
                | set(inspected["system_optimal_weights_json"])
                | set(inspected["approved_weights_json"])
            )
            w_df = pd.DataFrame(
                [
                    {
                        "Ticker": t,
                        "Policy SAA %": f"{inspected['policy_saa_weights_json'].get(t, 0.0):.2%}",
                        "Pure System %": f"{inspected['system_optimal_weights_json'].get(t, 0.0):.2%}",
                        "Approved %": f"{inspected['approved_weights_json'].get(t, 0.0):.2%}",
                        "Human Override Δ": (
                            f"{inspected['approved_weights_json'].get(t, 0.0) - inspected['system_optimal_weights_json'].get(t, 0.0):+.2%}"
                        ),
                    }
                    for t in all_t
                ]
            )
            st.dataframe(w_df, width="stretch", hide_index=True)
        with ins_r:
            st.markdown("**Governance Thesis & Frozen 4-Spoke Signal Snapshot**")
            if inspected["override_flag"]:
                st.warning(f"**Override Thesis (Δ = {float(inspected['override_l1_delta']):.2%}):** {inspected['override_thesis']}")
            else:
                st.success("Pure System Optimal weights approved with 0% discretionary override.")
            st.json(inspected["signal_snapshot_json"] or {})

    # === TAB 3: PAPER TRADE EXECUTION BLOTTER ===
    with t_trades:
        filter_opts = ["ALL DECISIONS", *list(dec_labels.keys())]
        picked_tr_filter = st.selectbox(
            "Filter Paper Trades by Decision",
            options=filter_opts,
            format_func=lambda v: "All Committed Decisions" if v == "ALL DECISIONS" else dec_labels[v],
        )
        filtered_trades = [
            tr
            for tr in trades_dicts
            if picked_tr_filter == "ALL DECISIONS" or tr["decision_id"] == picked_tr_filter
        ]

        if filtered_trades:
            tr_df = pd.DataFrame(
                [
                    {
                        "Trade Date": str(tr["trade_date"]),
                        "Decision": str(tr["decision_id"])[:8],
                        "Ticker": tr["ticker"],
                        "Action": tr["action"],
                        "Prior %": f"{float(tr['prior_weight']):.2%}",
                        "Target %": f"{float(tr['target_weight']):.2%}",
                        "Shift": f"{float(tr['delta_weight']):+.2%}",
                        "Notional ($)": f"${float(tr['notional_usd']):,.0f}" if float(tr["notional_usd"]) > 0 else "—",
                        "Exec Price": f"${float(tr['exec_price']):,.2f}" if tr["exec_price"] is not None else "—",
                        "Est. Slippage (bps)": f"{float(tr['est_slippage_bps']):.2f}",
                    }
                    for tr in filtered_trades
                ]
            )
            st.dataframe(tr_df, width="stretch", hide_index=True)
            st.download_button(
                "Download Paper Trade Blotter (CSV)",
                data=tr_df.to_csv(index=False).encode("utf-8"),
                file_name=f"paper_trades_{selected_client_name.replace(' ', '_')}.csv",
                mime="text/csv",
            )
        else:
            st.caption("No paper trades recorded for this selection.")


render_decision_ledger_page()
