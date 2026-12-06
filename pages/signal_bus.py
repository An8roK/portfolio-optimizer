"""Stage 2: Glass-Box 4-Spoke Signal Bus Intelligence (route '/signals')."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.ips.intake import RRTTLLUProfile
from core.ips.presets import PERSONA_PRESETS, get_preset_by_name
from core.signals.contracts import SpokeHealthStatus
from core.signals.funnel import evaluate_universe_funnel
from core.solver.runner import select_mandate_solver_universe
from ui.cache import load_signal_bus_snapshot
from ui.charts import (
    plot_credit_spreads,
    plot_equity_alpha_vs_credit,
    plot_etf_risk_return_duration,
    plot_issuer_distress_radar,
    plot_macro_forecast_trajectory,
    plot_macro_quadrant,
)
from ui.components import (
    get_active_mandate_context,
    render_process_ribbon,
    set_active_mandate_context,
)


def _mandate_macro_regions(eligible_markets: list[str]) -> set[str]:
    """Map client eligible markets onto the 13 Gold Macro region codes for chart highlighting."""
    mkts = set(eligible_markets)
    active: set[str] = set()
    if "US" in mkts:
        active.add("USA")
    if "India" in mkts:
        active.add("IND")
    if "Dev Ex-US" in mkts:
        active.update({"CAN", "DEU", "FRA", "GBR", "JPN", "G4E"})
    if "EM" in mkts:
        active.update({"BRA", "CHN", "KOR"})
    if len(mkts) >= 2:
        active.update({"G20", "GLOBAL_SYNC"})
    return active


def _render_telemetry_strip(health_list: list[SpokeHealthStatus]) -> None:
    cols = st.columns(max(len(health_list), 1))
    for col, h in zip(cols, health_list):
        badge = "🟢 LIVE" if h.status == "LIVE" else ("🟡 DEGRADED" if h.status == "DEGRADED" else "🔴 OFFLINE")
        as_of = h.as_of_date.isoformat() if h.as_of_date else "N/A"
        with col:
            with st.container(border=True):
                st.markdown(f"**{h.spoke_name}** &nbsp; `{badge}`")
                st.caption(f"`{h.dataset_table}`")
                k1, k2 = st.columns(2)
                k1.metric("Rows", f"{h.row_count:,}")
                k2.metric("DQ Pass", f"{h.dq_pass_rate:.1%}" if h.row_count > 0 else "—")
                st.caption(f"As of **{as_of}** · {h.message}")


def render_signal_bus_page() -> None:
    snapshot = load_signal_bus_snapshot()
    ctx = get_active_mandate_context()

    # Sidebar: Allow switching among the 7 institutional personas or keeping the active Stage 1 context
    with st.sidebar:
        st.header("Signal Bus Lens")
        preset_names = [p.name for p in PERSONA_PRESETS]
        default_label = (
            f"Active Stage 1 ({ctx['client_name']})" if ctx and ctx.get("client_name") else preset_names[0]
        )
        options = ([default_label] if ctx and ctx.get("client_name") else []) + [
            n for n in preset_names if not (ctx and n == ctx.get("client_name") and default_label.startswith("Active"))
        ]
        selected_lens = st.selectbox("Annotate Signal Bus by Mandate", options=options)

        if ctx and selected_lens == default_label:
            profile = RRTTLLUProfile.model_validate(ctx["profile_json"])
            client_name = str(ctx["client_name"])
            persona_tag = str(ctx.get("persona_tag", ""))
            ips_version_id = ctx.get("ips_version_id")
            version_num = ctx.get("version_num") or 1
            customized = bool(ctx.get("customized", False))
        else:
            preset = get_preset_by_name(selected_lens) or PERSONA_PRESETS[0]
            profile = preset.profile
            client_name = preset.name
            persona_tag = preset.persona_tag
            ips_version_id = None
            version_num = 1
            customized = False

        st.divider()
        if st.button("← Back to 1. IPS Studio", use_container_width=True):
            st.switch_page("pages/ips_workbench.py")

    funnel = evaluate_universe_funnel(
        snapshot=snapshot,
        eligible_asset_classes=profile.eligible_asset_classes,
        eligible_markets=profile.eligible_markets,
        min_factor_coverage_pct=profile.min_factor_coverage_pct,
        credit_veto_tier=profile.credit_veto_tier,
        excluded_tickers=profile.excluded_tickers,
        max_satellite_holdings=profile.max_satellite_holdings,
        satellite_sleeve_cap_pct=profile.satellite_sleeve_cap_pct,
    )
    funnel_statuses = funnel.status_by_ticker()

    # Keep session context synchronized for Stage 3 handoff with balanced multi-asset basket
    balanced_tickers = select_mandate_solver_universe(funnel, max_assets=24)
    set_active_mandate_context(
        client_id=ctx.get("client_id") if ctx else None,
        client_name=client_name,
        persona_tag=persona_tag,
        ips_version_id=ips_version_id,
        version_num=version_num,
        profile=profile,
        active_tickers=balanced_tickers,
        customized=customized,
    )

    # --- 4-Stage Process Ribbon ---
    funnel_chip = (
        f"220 → {funnel.active_count} active "
        f"({len(funnel.core_etfs)} Core ETFs + {len(funnel.selected_satellites)} Satellites)"
        if snapshot.total_bus_assets > 0
        else "Signal Bus offline"
    )
    render_process_ribbon(
        active_stage=2,
        mandate_label=f"{client_name} · IPS v{version_num}" + (" · Customized" if customized else ""),
        funnel_summary=funnel_chip,
    )

    # --- Header & Forward CTA to Stage 3 ---
    top_l, top_r = st.columns([3.1, 1.9])
    with top_l:
        st.title("2. Signal Bus Intelligence")
        st.caption(
            "Glass-box inspection of the live 4-dataset Gold BigQuery Signal Bus (`an8rok-labs`, location `US`), "
            "annotated directly by the active client's IPS gates."
        )
    with top_r:
        st.write("")
        if st.button(
            "Launch Stage 3: Quant Optimizer with Filtered Universe →",
            type="primary",
            use_container_width=True,
            key="cta_stage3_top",
        ):
            qparams = {"ips_version_id": str(ips_version_id)} if ips_version_id else {}
            qparams["source"] = "signal_bus"
            st.switch_page("pages/quant_sandbox.py", query_params=qparams)

    # --- Active Client IPS Filter Context Bar ---
    st.info(
        f"**Active Mandate Lens: {client_name}** ({persona_tag})  \n"
        f"**Markets:** {', '.join(profile.eligible_markets) or 'None'} · "
        f"**Asset Classes:** {', '.join(profile.eligible_asset_classes) or 'None'} · "
        f"**Credit Veto:** `{profile.credit_veto_tier}` · "
        f"**Coverage Floor:** `{profile.min_factor_coverage_pct:.0f}%` · "
        f"**Satellite Cap:** `{profile.satellite_sleeve_cap_pct:.0f}%` (Top `{profile.max_satellite_holdings}`)"
    )

    # --- 4-Spoke Telemetry Health Strip ---
    _render_telemetry_strip(snapshot.health)

    if snapshot.source_mode == "OFFLINE":
        st.error(
            "BigQuery Signal Bus is currently unreachable. Verify GCP credentials (`gcloud auth application-default login`) "
            "or network access to `an8rok-labs`."
        )
        return

    # --- Four Focused Visual Tabs ---
    t_macro, t_eq_cr, t_credit, t_etf = st.tabs(
        [
            "1. Global Macro Weather",
            "2. Equity Alpha vs. Value-Trap Matrix",
            "3. Credit Stress Radar",
            "4. Core ETF Building Blocks",
        ]
    )

    # === TAB 1: GLOBAL MACRO WEATHER (SPOKE 1) ===
    with t_macro:
        active_regions = _mandate_macro_regions(profile.eligible_markets)
        st.plotly_chart(
            plot_macro_quadrant(snapshot.macro_regions, active_region_codes=active_regions),
            theme="streamlit",
            width="stretch",
        )

        all_codes = [r.region_code for r in snapshot.macro_regions]
        default_codes = [c for c in ("USA", "IND", "GLOBAL_SYNC", "G4E") if c in all_codes and (c in active_regions or c == "GLOBAL_SYNC")]
        if not default_codes and all_codes:
            default_codes = all_codes[:3]

        selected_codes = st.multiselect(
            "Compare 18-Month Forward Kalman Trajectories",
            options=all_codes,
            default=default_codes[:4],
        )
        if selected_codes:
            st.plotly_chart(
                plot_macro_forecast_trajectory(snapshot.macro_regions, selected_codes=selected_codes),
                theme="streamlit",
                width="stretch",
            )

        macro_df = pd.DataFrame(
            [
                {
                    "Region": r.region_code,
                    "Name": r.region_name,
                    "In Mandate": "YES" if r.region_code in active_regions else "—",
                    "Phase": r.phase_label,
                    "Cycle Level": f"{r.cycle_level:+.2f}",
                    "Momentum": f"{r.cycle_velocity:+.3f}",
                    "12M Rec Prob": f"{r.rec_prob_12m:.1%}",
                    "Inflation Z": f"{r.inflation_z:+.2f}",
                    "Benchmark ETF": r.benchmark_etf,
                    "As Of": r.as_of_date.isoformat(),
                }
                for r in snapshot.macro_regions
            ]
        )
        st.dataframe(macro_df, width="stretch", hide_index=True)

    # === TAB 2: EQUITY ALPHA VS VALUE-TRAP MATRIX (SPOKES 2 x 3 JOINED) ===
    with t_eq_cr:
        f1, f2 = st.columns(2)
        eq_sectors = sorted({e.canonical_sector for e in snapshot.equities if e.canonical_sector})
        with f1:
            mkt_filter = st.selectbox("Market Filter", options=["All", "US", "India"])
        with f2:
            sec_filter = st.selectbox("Sector Filter", options=["All", *eq_sectors])

        st.plotly_chart(
            plot_equity_alpha_vs_credit(
                funnel=funnel,
                credit_veto_tier=profile.credit_veto_tier,
                market_filter=mkt_filter,
                sector_filter=sec_filter,
            ),
            theme="streamlit",
            width="stretch",
        )

        col_sel, col_veto = st.columns(2)
        with col_sel:
            st.markdown(f"#### Top Selected Satellites ({len(funnel.selected_satellites)})")
            if funnel.selected_satellites:
                cr_by_sid = snapshot.credit_by_security_id()
                sel_df = pd.DataFrame(
                    [
                        {
                            "Ticker": q.ticker,
                            "Company": q.company_name,
                            "Mkt": q.ips_market,
                            "Sector": q.canonical_sector,
                            "Alpha Z": f"{q.composite_alpha_z:+.2f}" if q.composite_alpha_z is not None else "—",
                            "Cov %": f"{q.factor_coverage_pct:.0f}%",
                            "Credit Tier": (cr_by_sid[q.security_id].distress_tier if q.security_id in cr_by_sid else "UNSCORED"),
                            "12M PD": (
                                f"{cr_by_sid[q.security_id].pd_12m:.2%}"
                                if q.security_id in cr_by_sid and cr_by_sid[q.security_id].pd_12m is not None
                                else "—"
                            ),
                        }
                        for q in funnel.selected_satellites
                    ]
                )
                st.dataframe(sel_df, width="stretch", hide_index=True)
            else:
                st.caption("No single-stock satellites selected under current IPS mandate (Pure Core-ETF mode).")

        with col_veto:
            vetoed_rows = [
                r
                for r in funnel.audit_rows
                if r.asset_type == "EQUITY" and r.dropped_at_stage in {"Stage 3: Credit Distress Veto", "Stage 2: Data Integrity"}
            ]
            vetoed_rows.sort(key=lambda r: -(r.composite_alpha_z if r.composite_alpha_z is not None else -99.0))
            st.markdown(f"#### Vetoed Value Traps & DQ Rejects ({len(vetoed_rows)})")
            if vetoed_rows:
                veto_df = pd.DataFrame(
                    [
                        {
                            "Ticker": r.ticker,
                            "Mkt": r.market_label,
                            "Alpha Z": f"{r.composite_alpha_z:+.2f}" if r.composite_alpha_z is not None else "—",
                            "Tier": r.distress_tier or "UNSCORED",
                            "12M PD": f"{r.pd_12m:.2%}" if r.pd_12m is not None else "—",
                            "Rejection Reason": r.reason,
                        }
                        for r in vetoed_rows[:15]
                    ]
                )
                st.dataframe(veto_df, width="stretch", hide_index=True)
            else:
                st.caption("Zero equities rejected at DQ or Credit Veto gates under current IPS.")

    # === TAB 3: CREDIT STRESS RADAR (SPOKE 3) ===
    with t_credit:
        if snapshot.credit_spreads:
            latest_sp = snapshot.credit_spreads[-1]
            sk1, sk2, sk3, sk4 = st.columns(4)
            sk1.metric("Spread Regime", latest_sp.spread_regime)
            sk2.metric("ICE BofA HY OAS", f"{latest_sp.hy_oas_bps:,.0f} bps" if latest_sp.hy_oas_bps else "—")
            sk3.metric("ICE BofA IG OAS", f"{latest_sp.ig_oas_bps:,.0f} bps" if latest_sp.ig_oas_bps else "—")
            sk4.metric("Moody's BAA – 10Y", f"{latest_sp.moodys_baa_10y_bps:,.0f} bps" if latest_sp.moodys_baa_10y_bps else "—")

        spread_view = st.radio(
            "Credit Spread History Window",
            options=["3Y ICE BofA HY & IG OAS", "1986–2026 Moody's BAA10Y & AAA10Y"],
            horizontal=True,
        )
        mode_key = "3Y_OAS" if spread_view.startswith("3Y") else "LONG_MOODYS"
        st.plotly_chart(
            plot_credit_spreads(snapshot.credit_spreads, mode=mode_key),
            theme="streamlit",
            width="stretch",
        )

        st.plotly_chart(
            plot_issuer_distress_radar(snapshot.credit_issuers, funnel_statuses=funnel_statuses),
            theme="streamlit",
            width="stretch",
        )

    # === TAB 4: CORE ETF BUILDING BLOCKS (SPOKE 4) ===
    with t_etf:
        st.plotly_chart(
            plot_etf_risk_return_duration(snapshot.etfs, funnel_statuses=funnel_statuses),
            theme="streamlit",
            width="stretch",
        )

        etf_df = pd.DataFrame(
            [
                {
                    "Ticker": e.ticker,
                    "IPS Badge": "IN MANDATE" if funnel_statuses.get(e.ticker) == "CORE" else "FILTERED OUT",
                    "Name": e.name,
                    "IPS Class": e.ips_asset_class,
                    "Region": e.region_code,
                    "1Y Return": f"{e.return_1y:+.2%}" if e.return_1y is not None else "—",
                    "252D Vol": f"{e.vol_252d:.2%}" if e.vol_252d is not None else "—",
                    "10Y Rate Beta": f"{e.rate_beta_10y:+.2f}" if e.rate_beta_10y is not None else "—",
                    "1Y Sharpe": f"{e.sharpe_1y:.2f}" if e.sharpe_1y is not None else "—",
                    "Expense Ratio": f"{e.expense_ratio:.2%}" if e.expense_ratio is not None else "—",
                }
                for e in snapshot.etfs
            ]
        )
        etf_df = etf_df.sort_values(by=["IPS Badge", "IPS Class", "Ticker"], ascending=[False, True, True])
        st.dataframe(etf_df, width="stretch", hide_index=True)

    st.divider()
    if st.button(
        "Launch Stage 3: Quant Optimizer with Filtered Universe →",
        type="primary",
        use_container_width=True,
        key="cta_stage3_bottom",
    ):
        qparams = {"ips_version_id": str(ips_version_id)} if ips_version_id else {}
        qparams["source"] = "signal_bus"
        st.switch_page("pages/quant_sandbox.py", query_params=qparams)


render_signal_bus_page()
