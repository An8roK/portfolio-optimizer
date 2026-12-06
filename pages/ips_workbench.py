"""Stage 1: IPS Studio & Subtractive Universe Funnel (default route '/' and '/ips')."""

from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from core.engine.contracts import ConstraintSpec
from core.engine.data import BENCHMARK_TICKER, DataValidationError, parse_tickers
from core.engine.optimizer import (
    OptimizationError,
    compute_return_stats,
    optimize_from_constraint_spec,
)
from core.ips.compiler import compile_ips_to_constraints, governing_risk_tier
from core.ips.goals import run_goal_funding_monte_carlo
from core.ips.intake import (
    ALL_ASSET_CLASSES,
    ALL_MARKETS,
    ConflictFlag,
    LiquidityMilestone,
    RRTTLLUProfile,
    compute_risk_glidepath,
    create_default_max_universe_profile,
    diff_rrttllu_profiles,
)
from core.ips.pdf_export import build_complete_executive_dossier_pdf, generate_ips_pdf
from core.ledger.contracts import ShadowNavMetrics
from core.ips.presets import PERSONA_PRESETS, PersonaPreset, get_preset_by_name
from core.ips.rebalancer import compute_drift_and_rebalance
from core.signals.contracts import SignalBusSnapshot
from core.signals.funnel import evaluate_universe_funnel
from core.solver.contracts import (
    SOLVER_DISPLAY_NAMES,
    OptimizationRequest,
    SolverMethod,
)
from core.solver.runner import (
    build_asset_metadata_from_snapshot,
    select_mandate_solver_universe,
    solve_portfolio,
)
from db.repository import (
    create_client,
    create_ips_version,
    get_client,
    get_latest_snapshot,
    get_shadow_nav_series,
    list_clients,
    list_decisions_for_client,
    list_ips_versions,
    list_rebalance_events,
    record_rebalance_event,
    save_portfolio_snapshot,
)
from db.seed import seed_database
from db.session import DatabaseConfigError, get_session
from ui.cache import (
    fetch_price_history,
    load_credit_spread_history,
    load_macro_history,
    load_market_data,
    load_signal_bus_snapshot,
)
from ui.charts import (
    plot_drift_corridors,
    plot_goal_funding_fan,
    plot_ips_weights,
    plot_risk_glidepath,
    plot_universe_funnel,
)
from ui.components import (
    render_process_ribbon,
    render_signal_bus_pill,
    set_active_mandate_context,
)


def _render_conflict_banners(conflicts: list[ConflictFlag]) -> None:
    if not conflicts:
        st.success("No material RRTTLLU policy conflicts detected. Compiled IPS is internally consistent.")
        return
    for flag in conflicts:
        body = (
            f"**[{flag.severity}] {flag.title}** ({flag.category})  \n"
            f"{flag.detail}  \n*Recommendation:* {flag.recommendation}"
        )
        if flag.severity == "HIGH":
            st.error(body)
        elif flag.severity == "MEDIUM":
            st.warning(body)
        else:
            st.info(body)


def _solve_saa_weights(
    profile: RRTTLLUProfile,
    spec: ConstraintSpec,
    snapshot: SignalBusSnapshot | None = None,
) -> tuple[dict[str, float], str]:
    """Solve Strategic Asset Allocation weights via governing modular solver, with graceful fallback."""
    eligible = spec.effective_tickers()
    if len(eligible) < 2:
        raise OptimizationError("At least 2 non-excluded tickers are required to solve an SAA.")

    try:
        bundle, _ = load_market_data(tuple(spec.tickers), lookback_years=spec.lookback_years)
        daily_rets = bundle.asset_prices.pct_change().dropna(how="any")
        method = SolverMethod(profile.optimization_method)
        meta = build_asset_metadata_from_snapshot(list(bundle.asset_prices.columns), snapshot)
        req = OptimizationRequest(
            tickers=list(bundle.asset_prices.columns),
            asset_metadata=meta,
            returns_df=daily_rets,
            risk_free_rate=spec.risk_free_rate,
            spec=spec,
            method=method,
            signal_snapshot=snapshot,
        )
        res = solve_portfolio(req)
        weights = {t: round(float(w), 6) for t, w in res.weights.items() if float(w) > 1e-5}
        return (
            weights,
            f"Solved via {res.display_name} (Sharpe {res.sharpe_ratio:.2f}, Vol {res.annualized_vol:.1%})",
        )
    except (DataValidationError, OptimizationError, ValueError) as exc:
        eq = round(1.0 / len(eligible), 6)
        weights = {t: eq for t in eligible}
        return weights, f"Used equal-weight fallback across eligible assets ({exc})"


def _format_milestones_text(milestones: list[LiquidityMilestone]) -> str:
    return "\n".join(f"{m.year}, {m.amount:.0f}, {m.label}" for m in milestones)


def _parse_milestones_text(raw: str) -> list[LiquidityMilestone]:
    parsed: list[LiquidityMilestone] = []
    for line in raw.splitlines():
        clean = line.strip()
        if not clean:
            continue
        parts = [p.strip() for p in clean.split(",", maxsplit=2)]
        if len(parts) < 3:
            continue
        try:
            parsed.append(
                LiquidityMilestone(
                    year=int(parts[0]),
                    amount=float(parts[1].replace("$", "").replace(",", "")),
                    label=parts[2],
                )
            )
        except Exception:
            continue
    return parsed


def _apply_profile_to_widget_state(prefix: str, prof: RRTTLLUProfile) -> None:
    """Seed Streamlit widget keys cleanly when switching client/version or loading a preset."""
    st.session_state[f"{prefix}_horizon_type"] = prof.horizon_type
    st.session_state[f"{prefix}_horizon_years"] = min(max(int(prof.horizon_years), 1), 40)
    st.session_state[f"{prefix}_glidepath_enabled"] = bool(prof.glidepath_enabled)
    st.session_state[f"{prefix}_target_ret_pct"] = min(max(round(prof.target_annual_return * 100.0, 2), 1.0), 25.0)
    st.session_state[f"{prefix}_max_dd_pct"] = min(max(int(round(prof.max_acceptable_drawdown * 100)), 5), 50)
    st.session_state[f"{prefix}_risk_ability"] = prof.risk_ability
    st.session_state[f"{prefix}_risk_willingness"] = prof.risk_willingness
    st.session_state[f"{prefix}_objective_mode"] = prof.objective_mode
    st.session_state[f"{prefix}_inv_stage"] = prof.investment_stage
    st.session_state[f"{prefix}_account_type"] = prof.account_type
    st.session_state[f"{prefix}_tax_bracket_pct"] = round(prof.tax_bracket * 100.0, 1)
    st.session_state[f"{prefix}_rebalance_band_pct"] = round(prof.rebalance_band_pct * 100.0, 1)
    st.session_state[f"{prefix}_port_value"] = float(prof.portfolio_value)
    st.session_state[f"{prefix}_near_cash"] = float(prof.near_term_cash_need_12m)
    st.session_state[f"{prefix}_emergency_pct"] = int(round(prof.emergency_reserve_pct * 100))
    st.session_state[f"{prefix}_ann_contrib"] = float(prof.annual_contribution)
    st.session_state[f"{prefix}_ann_withdraw"] = float(prof.annual_withdrawal)
    st.session_state[f"{prefix}_eligible_ac"] = list(prof.eligible_asset_classes)
    st.session_state[f"{prefix}_eligible_mkt"] = list(prof.eligible_markets)
    st.session_state[f"{prefix}_credit_veto"] = prof.credit_veto_tier
    st.session_state[f"{prefix}_max_sat"] = int(prof.max_satellite_holdings)
    st.session_state[f"{prefix}_sat_cap"] = float(prof.satellite_sleeve_cap_pct)
    st.session_state[f"{prefix}_min_cov"] = float(prof.min_factor_coverage_pct)
    st.session_state[f"{prefix}_taa_budget"] = float(prof.taa_tilt_budget_pct)
    st.session_state[f"{prefix}_slippage_bps"] = float(prof.est_slippage_bps)
    st.session_state[f"{prefix}_no_trade_buf"] = float(prof.no_trade_buffer_pct)
    st.session_state[f"{prefix}_cadence"] = prof.rebalance_cadence
    st.session_state[f"{prefix}_opt_method"] = (
        prof.optimization_method
        if prof.optimization_method in {m.value for m in SolverMethod}
        else SolverMethod.BL_MVO.value
    )
    st.session_state[f"{prefix}_universe_raw"] = ", ".join(prof.investment_universe)
    st.session_state[f"{prefix}_excluded_raw"] = ", ".join(prof.excluded_tickers)
    st.session_state[f"{prefix}_conc_ticker"] = prof.concentrated_holding_ticker or ""
    st.session_state[f"{prefix}_conc_cap"] = round((prof.concentrated_holding_max_pct or 0.15) * 100.0, 1)
    st.session_state[f"{prefix}_single_cap"] = int(round(prof.single_issuer_cap * 100))
    st.session_state[f"{prefix}_jurisdiction"] = prof.jurisdiction
    st.session_state[f"{prefix}_milestones"] = _format_milestones_text(prof.milestones)
    st.session_state[f"{prefix}_target_terminal"] = float(prof.target_terminal_wealth)
    st.session_state[f"{prefix}_notes"] = prof.unique_notes


def _profile_differs_from_saved(base: RRTTLLUProfile, live: RRTTLLUProfile) -> bool:
    return base.model_dump(mode="json") != live.model_dump(mode="json")


def render_ips_workbench() -> None:
    snapshot = load_signal_bus_snapshot()

    # --- Load Clients from PostgreSQL (auto-seeding any missing Phase-1 personas idempotently) ---
    db_available = True
    db_error_msg: str | None = None
    clients: list[Any] = []
    try:
        with get_session() as session:
            clients = list_clients(session)
            existing_names = {c.name for c in clients}
            if any(p.name not in existing_names for p in PERSONA_PRESETS):
                seed_database()
                clients = list_clients(session)
    except (DatabaseConfigError, SQLAlchemyError) as exc:
        db_available = False
        db_error_msg = str(exc)

    # --- Sidebar Client Mandate, 7-Persona Quick-Load & New Client ---
    selected_client_id: int | None = None
    selected_version_id: int | None = None
    client: Any = None
    versions: list[Any] = []
    latest_snapshot: Any = None
    rebalance_history: list[Any] = []
    fallback_preset: PersonaPreset = PERSONA_PRESETS[0]

    with st.sidebar:
        st.header("Client Mandate Governance")

        if db_available and clients:
            client_options = {c.id: f"{c.name} — {c.persona_tag}" for c in clients}
            selected_client_id = st.selectbox(
                "Active Client Mandate",
                options=list(client_options.keys()),
                format_func=lambda cid: client_options[cid],
            )

            with st.expander("+ Create New Client (Max Universe)", expanded=False):
                with st.form("new_client_form", clear_on_submit=True):
                    new_name = st.text_input("Client / Entity Name", placeholder="e.g., Jordan Patel Family Trust")
                    new_tag = st.text_input("Persona Tag", value="Custom Mandate • Full Signal Bus")
                    new_tax = st.number_input("Tax Bracket (%)", min_value=0.0, max_value=55.0, value=32.0, step=1.0)
                    new_horizon = st.number_input("Time Horizon (Years)", min_value=1, max_value=50, value=15, step=1)
                    new_val = st.number_input("Initial Portfolio ($)", min_value=10_000.0, value=1_000_000.0, step=50_000.0)
                    if st.form_submit_button("Create Client & Initial v1 IPS", use_container_width=True):
                        if not new_name.strip():
                            st.error("Client name is required.")
                        else:
                            try:
                                starter_profile = create_default_max_universe_profile(
                                    portfolio_value=float(new_val),
                                    tax_bracket=new_tax / 100.0,
                                    horizon_years=int(new_horizon),
                                )
                                starter_spec, starter_conflicts = compile_ips_to_constraints(starter_profile)
                                starter_weights = {"VTI": 0.35, "VXUS": 0.15, "BND": 0.25, "SGOV": 0.15, "GLD": 0.10}
                                starter_holdings = {t: round(w * float(new_val), 2) for t, w in starter_weights.items()}
                                with get_session() as s:
                                    c = create_client(s, new_name, new_tag, new_tax / 100.0, int(new_horizon))
                                    create_ips_version(
                                        s, c.id, starter_profile, starter_spec, starter_conflicts, starter_weights
                                    )
                                    save_portfolio_snapshot(s, c.id, date.today(), starter_holdings)
                                st.success(f"Created '{new_name}' starting at full 220-asset universe.")
                                st.rerun()
                            except Exception as create_exc:
                                st.error(f"Could not create client: {create_exc}")
        else:
            preset_names = [p.name for p in PERSONA_PRESETS]
            picked_name = st.selectbox(
                "Active Persona (Offline Mode)",
                options=preset_names,
                format_func=lambda n: f"{n} — {(get_preset_by_name(n).persona_tag if get_preset_by_name(n) else '')}",
            )
            fallback_preset = get_preset_by_name(picked_name) or PERSONA_PRESETS[0]

    # Load full active client state from PostgreSQL when connected
    if db_available and selected_client_id is not None:
        with get_session() as session:
            client = get_client(session, selected_client_id)
            versions = list_ips_versions(session, selected_client_id)
            latest_snapshot = get_latest_snapshot(session, selected_client_id)
            rebalance_history = list_rebalance_events(session, selected_client_id)

        if client is None or not versions:
            st.error("Selected client has no IPS versions in PostgreSQL.")
            st.stop()

        with st.sidebar:
            version_labels = {
                v.id: f"v{v.version_num} ({v.status.upper()}) — {v.created_at.strftime('%Y-%m-%d')}"
                for v in versions
            }
            selected_version_id = st.selectbox(
                "IPS Version",
                options=list(version_labels.keys()),
                format_func=lambda vid: version_labels[vid],
            )
        active_version = next(v for v in versions if v.id == selected_version_id)
        saved_profile = RRTTLLUProfile.model_validate(active_version.rrttllu_json)
        saved_spec = ConstraintSpec.model_validate(active_version.compiled_constraints_json)
        saved_conflicts = [ConflictFlag.model_validate(c) for c in (active_version.conflict_flags or [])]
        alloc_rows = [
            {
                "ticker": a.ticker,
                "target_weight": float(a.target_weight),
                "min_band": float(a.min_band),
                "max_band": float(a.max_band),
            }
            for a in active_version.target_allocations
        ]
        client_name = client.name
        persona_tag = client.persona_tag
        version_num = active_version.version_num
        version_status = active_version.status
        state_key = f"db_{client.id}_{active_version.id}"
    else:
        active_version = None
        saved_profile = fallback_preset.profile
        saved_spec, saved_conflicts = compile_ips_to_constraints(saved_profile)
        alloc_rows = [
            {
                "ticker": t,
                "target_weight": w,
                "min_band": max(0.0, w - saved_profile.rebalance_band_pct),
                "max_band": min(1.0, w + saved_profile.rebalance_band_pct),
            }
            for t, w in fallback_preset.target_weights.items()
        ]
        client_name = fallback_preset.name
        persona_tag = fallback_preset.persona_tag
        version_num = 1
        version_status = "preview"
        state_key = f"preset_{fallback_preset.name}"

    target_weights_map = {r["ticker"]: r["target_weight"] for r in alloc_rows}

    # Initialize live slider state when switching mandates/versions
    prefix = f"ips_studio_{state_key}"
    if st.session_state.get("ips_studio_loaded_key") != prefix:
        _apply_profile_to_widget_state(prefix, saved_profile)
        st.session_state["ips_studio_loaded_key"] = prefix

    # --- Sidebar Quick-Load Archetype Presets ---
    with st.sidebar:
        st.divider()
        st.caption("Quick-Load Archetype Template")
        preset_choice = st.selectbox(
            "Apply Preset Sliders",
            options=["— Keep Current Mandate —", "Blank Max-Universe (220 Assets)", *[p.name for p in PERSONA_PRESETS]],
            key=f"{prefix}_preset_picker",
        )
        if st.button("Apply Template to Sliders", use_container_width=True):
            if preset_choice == "Blank Max-Universe (220 Assets)":
                _apply_profile_to_widget_state(prefix, create_default_max_universe_profile())
                st.rerun()
            else:
                picked = get_preset_by_name(preset_choice)
                if picked is not None:
                    _apply_profile_to_widget_state(prefix, picked.profile)
                    st.rerun()

    # Construct live profile from current slider state so Funnel & Glidepath update instantaneously
    def _build_live_profile_from_state() -> RRTTLLUProfile:
        raw_univ = st.session_state.get(f"{prefix}_universe_raw", ", ".join(saved_profile.investment_universe))
        try:
            parsed_univ = parse_tickers(raw_univ)
        except DataValidationError:
            parsed_univ = list(saved_profile.investment_universe)
        raw_excl = st.session_state.get(f"{prefix}_excluded_raw", ", ".join(saved_profile.excluded_tickers))
        parsed_excl = (
            [t.strip().upper() for t in raw_excl.replace(";", ",").split(",") if t.strip()]
            if str(raw_excl).strip()
            else []
        )
        conc_tkr = str(st.session_state.get(f"{prefix}_conc_ticker", "")).strip().upper() or None
        conc_cap_val = (
            float(st.session_state.get(f"{prefix}_conc_cap", 15.0)) / 100.0 if conc_tkr else None
        )
        return RRTTLLUProfile(
            target_annual_return=float(st.session_state.get(f"{prefix}_target_ret_pct", saved_profile.target_annual_return * 100.0)) / 100.0,
            income_need_annual=float(st.session_state.get(f"{prefix}_ann_withdraw", saved_profile.annual_withdrawal)),
            inflation_assumption=saved_profile.inflation_assumption,
            objective_mode=st.session_state.get(f"{prefix}_objective_mode", saved_profile.objective_mode),
            risk_ability=st.session_state.get(f"{prefix}_risk_ability", saved_profile.risk_ability),
            risk_willingness=st.session_state.get(f"{prefix}_risk_willingness", saved_profile.risk_willingness),
            max_acceptable_drawdown=float(st.session_state.get(f"{prefix}_max_dd_pct", saved_profile.max_acceptable_drawdown * 100.0)) / 100.0,
            horizon_years=int(st.session_state.get(f"{prefix}_horizon_years", saved_profile.horizon_years)),
            horizon_type=st.session_state.get(f"{prefix}_horizon_type", saved_profile.horizon_type),
            investment_stage=st.session_state.get(f"{prefix}_inv_stage", saved_profile.investment_stage),
            milestones=_parse_milestones_text(st.session_state.get(f"{prefix}_milestones", _format_milestones_text(saved_profile.milestones))),
            tax_bracket=float(st.session_state.get(f"{prefix}_tax_bracket_pct", saved_profile.tax_bracket * 100.0)) / 100.0,
            account_type=st.session_state.get(f"{prefix}_account_type", saved_profile.account_type),
            portfolio_value=float(st.session_state.get(f"{prefix}_port_value", saved_profile.portfolio_value)),
            annual_contribution=float(st.session_state.get(f"{prefix}_ann_contrib", saved_profile.annual_contribution)),
            annual_withdrawal=float(st.session_state.get(f"{prefix}_ann_withdraw", saved_profile.annual_withdrawal)),
            near_term_cash_need_12m=float(st.session_state.get(f"{prefix}_near_cash", saved_profile.near_term_cash_need_12m)),
            emergency_reserve_pct=float(st.session_state.get(f"{prefix}_emergency_pct", saved_profile.emergency_reserve_pct * 100.0)) / 100.0,
            jurisdiction=str(st.session_state.get(f"{prefix}_jurisdiction", saved_profile.jurisdiction)).strip() or saved_profile.jurisdiction,
            single_issuer_cap=float(st.session_state.get(f"{prefix}_single_cap", saved_profile.single_issuer_cap * 100.0)) / 100.0,
            investment_universe=parsed_univ,
            excluded_tickers=parsed_excl,
            concentrated_holding_ticker=conc_tkr,
            concentrated_holding_max_pct=conc_cap_val,
            rebalance_band_pct=float(st.session_state.get(f"{prefix}_rebalance_band_pct", saved_profile.rebalance_band_pct * 100.0)) / 100.0,
            target_terminal_wealth=float(st.session_state.get(f"{prefix}_target_terminal", saved_profile.target_terminal_wealth)),
            risk_free_rate=saved_profile.risk_free_rate,
            lookback_years=saved_profile.lookback_years,
            unique_notes=str(st.session_state.get(f"{prefix}_notes", saved_profile.unique_notes)).strip(),
            eligible_asset_classes=list(st.session_state.get(f"{prefix}_eligible_ac", saved_profile.eligible_asset_classes)),
            eligible_markets=list(st.session_state.get(f"{prefix}_eligible_mkt", saved_profile.eligible_markets)),
            credit_veto_tier=st.session_state.get(f"{prefix}_credit_veto", saved_profile.credit_veto_tier),
            max_satellite_holdings=int(st.session_state.get(f"{prefix}_max_sat", saved_profile.max_satellite_holdings)),
            satellite_sleeve_cap_pct=float(st.session_state.get(f"{prefix}_sat_cap", saved_profile.satellite_sleeve_cap_pct)),
            min_factor_coverage_pct=float(st.session_state.get(f"{prefix}_min_cov", saved_profile.min_factor_coverage_pct)),
            taa_tilt_budget_pct=float(st.session_state.get(f"{prefix}_taa_budget", saved_profile.taa_tilt_budget_pct)),
            est_slippage_bps=float(st.session_state.get(f"{prefix}_slippage_bps", saved_profile.est_slippage_bps)),
            no_trade_buffer_pct=float(st.session_state.get(f"{prefix}_no_trade_buf", saved_profile.no_trade_buffer_pct)),
            rebalance_cadence=st.session_state.get(f"{prefix}_cadence", saved_profile.rebalance_cadence),
            glidepath_enabled=bool(st.session_state.get(f"{prefix}_glidepath_enabled", saved_profile.glidepath_enabled)),
            archetype_name=saved_profile.archetype_name,
            optimization_method=str(st.session_state.get(f"{prefix}_opt_method", saved_profile.optimization_method)),
        )

    live_profile = _build_live_profile_from_state()
    is_customized = _profile_differs_from_saved(saved_profile, live_profile)
    live_spec, live_conflicts = compile_ips_to_constraints(live_profile)
    funnel = evaluate_universe_funnel(
        snapshot=snapshot,
        eligible_asset_classes=live_profile.eligible_asset_classes,
        eligible_markets=live_profile.eligible_markets,
        min_factor_coverage_pct=live_profile.min_factor_coverage_pct,
        credit_veto_tier=live_profile.credit_veto_tier,
        excluded_tickers=live_profile.excluded_tickers,
        max_satellite_holdings=live_profile.max_satellite_holdings,
        satellite_sleeve_cap_pct=live_profile.satellite_sleeve_cap_pct,
    )
    glidepath_df = compute_risk_glidepath(live_profile)

    balanced_universe = select_mandate_solver_universe(funnel, max_assets=24)

    # Sync cross-page mandate context for Stage 2 & Stage 3
    set_active_mandate_context(
        client_id=selected_client_id,
        client_name=client_name,
        persona_tag=persona_tag,
        ips_version_id=active_version.id if active_version is not None else None,
        version_num=version_num,
        profile=live_profile,
        active_tickers=balanced_universe,
        customized=is_customized,
    )

    # --- 4-Stage Process Ribbon & Signal Bus Status Pill ---
    funnel_chip = (
        f"220 → {funnel.active_count} active "
        f"({len(funnel.core_etfs)} Core ETFs + {len(funnel.selected_satellites)} Satellites)"
        if snapshot.total_bus_assets > 0
        else "Signal Bus offline"
    )
    render_process_ribbon(
        active_stage=1,
        mandate_label=f"{client_name} · IPS v{version_num}" + (" · Customized" if is_customized else ""),
        funnel_summary=funnel_chip,
    )
    render_signal_bus_pill(snapshot)

    if not db_available:
        st.warning(
            f"PostgreSQL OLTP not connected ({db_error_msg}). Running in read-only 7-Persona Preview mode — "
            "all Signal Bus funnel, glidepath, and Stage 2/3 handoffs remain fully interactive."
        )

    # --- Top Mandate Header & Forward CTA Bar ---
    h_left, h_mid, h_right = st.columns([2.7, 1.7, 1.6])
    with h_left:
        custom_badge = "  ·  `Customized`" if is_customized else ""
        st.title("1. IPS Studio")
        st.caption(
            f"**{client_name}** ({persona_tag}) · IPS v{version_num} ({version_status.upper()}){custom_badge} · {live_profile.jurisdiction}"
        )
    with h_mid:
        st.write("")
        if st.button(
            "Inspect Signal Bus for This Mandate →",
            type="primary",
            use_container_width=True,
            key="cta_stage2_top",
        ):
            st.switch_page("pages/signal_bus.py")
    with h_right:
        st.write("")
        pdf_bytes = generate_ips_pdf(
            client_name=client_name,
            persona_tag=persona_tag,
            version_num=version_num,
            status=version_status,
            profile=live_profile,
            spec=live_spec,
            conflicts=live_conflicts,
            target_allocations=alloc_rows,
        )
        # Pre-capture plain-Python market, signal, and ledger inputs inside ScriptRunContext so
        # the lazy download callable stays instant on render and runs 100% outside ScriptRunContext.
        # Fetch Core ETFs + SPY first (pure BigQuery 10Y cache) so a yfinance satellite failure
        # can never empty the price panel needed for Section 4.3 Causal Walk-Forward Replay.
        dossier_target_w = {str(r["ticker"]): float(r["target_weight"]) for r in alloc_rows}
        dossier_core_tkrs = [e.ticker for e in funnel.core_etfs]
        if len(dossier_core_tkrs) < 2:
            dossier_core_tkrs = [t for t in live_spec.effective_tickers() if t != BENCHMARK_TICKER]
        core_fetch_tkrs = tuple(sorted(set(dossier_core_tkrs) | {BENCHMARK_TICKER}))
        full_fetch_tkrs = tuple(sorted(set(core_fetch_tkrs) | set(balanced_universe)))
        try:
            dossier_prices_df = fetch_price_history(full_fetch_tkrs, max_years=10)
        except Exception:
            try:
                dossier_prices_df = fetch_price_history(core_fetch_tkrs, max_years=10)
            except Exception:
                dossier_prices_df = pd.DataFrame()
        dossier_spy_series = (
            dossier_prices_df[BENCHMARK_TICKER]
            if (not dossier_prices_df.empty and BENCHMARK_TICKER in dossier_prices_df.columns)
            else (dossier_prices_df.iloc[:, 0] if not dossier_prices_df.empty else pd.Series(dtype=float))
        )
        dossier_macro_hist = load_macro_history(start_date="2017-01-01")
        dossier_spread_hist = load_credit_spread_history(start_date="2017-01-01")
        dossier_wf_cached = st.session_state.get(f"wf_latest_{client_name}")

        dossier_decisions: list[dict[str, Any]] = []
        dossier_shadow_metrics: ShadowNavMetrics | None = None
        if db_available and selected_client_id is not None:
            try:
                with get_session() as s_led:
                    db_decs = list_decisions_for_client(s_led, selected_client_id)
                    db_nav = get_shadow_nav_series(s_led, selected_client_id)
                    dossier_decisions = [
                        {
                            "decision_date": d.decision_date,
                            "solver_method": d.solver_method,
                            "override_flag": d.override_flag,
                            "override_l1_delta": d.override_l1_delta,
                            "est_friction_bps": d.est_friction_bps,
                            "override_thesis": d.override_thesis,
                            "policy_saa_weights_json": d.policy_saa_weights_json,
                            "approved_weights_json": d.approved_weights_json,
                        }
                        for d in db_decs
                    ]
                    if db_nav:
                        pol_r = float(db_nav[-1].policy_saa_nav / db_nav[0].policy_saa_nav - 1.0)
                        sys_r = float(db_nav[-1].pure_system_nav / db_nav[0].pure_system_nav - 1.0)
                        disc_r = float(db_nav[-1].discretionary_nav / db_nav[0].discretionary_nav - 1.0)
                        spy_r = float(db_nav[-1].benchmark_spy_nav / db_nav[0].benchmark_spy_nav - 1.0)
                        pol_s = pd.Series([p.policy_saa_nav for p in db_nav])
                        sys_s = pd.Series([p.pure_system_nav for p in db_nav])
                        disc_s = pd.Series([p.discretionary_nav for p in db_nav])
                        spy_s_nav = pd.Series([p.benchmark_spy_nav for p in db_nav])
                        dossier_shadow_metrics = ShadowNavMetrics(
                            start_date=db_nav[0].nav_date,
                            end_date=db_nav[-1].nav_date,
                            trading_days=len(db_nav),
                            policy_saa_return_pct=pol_r,
                            pure_system_return_pct=sys_r,
                            discretionary_return_pct=disc_r,
                            spy_return_pct=spy_r,
                            system_signal_alpha_bps=round((sys_r - pol_r) * 10_000.0, 2),
                            human_override_alpha_bps=round((disc_r - sys_r) * 10_000.0, 2),
                            total_active_alpha_bps=round((disc_r - pol_r) * 10_000.0, 2),
                            policy_max_dd_pct=float((pol_s / pol_s.cummax() - 1.0).min()),
                            system_max_dd_pct=float((sys_s / sys_s.cummax() - 1.0).min()),
                            discretionary_max_dd_pct=float((disc_s / disc_s.cummax() - 1.0).min()),
                            spy_max_dd_pct=float((spy_s_nav / spy_s_nav.cummax() - 1.0).min()),
                            cum_system_friction_bps=float(db_nav[-1].cum_system_friction_bps),
                            cum_discretionary_friction_bps=float(db_nav[-1].cum_discretionary_friction_bps),
                            override_count=sum(1 for d in dossier_decisions if d["override_flag"]),
                            decision_count=len(dossier_decisions),
                        )
            except Exception:
                dossier_decisions = []
                dossier_shadow_metrics = None

        def _build_ips_dossier_pdf() -> bytes:
            return build_complete_executive_dossier_pdf(
                client_name=client_name,
                persona_tag=persona_tag,
                version_num=version_num,
                status=version_status,
                profile=live_profile,
                spec=live_spec,
                conflicts=live_conflicts,
                funnel_result=funnel,
                snapshot=snapshot,
                prices_df=dossier_prices_df,
                spy_series=dossier_spy_series,
                macro_history_df=dossier_macro_hist,
                spread_history_df=dossier_spread_hist,
                policy_weights=dossier_target_w,
                target_weights=dossier_target_w,
                decisions=dossier_decisions,
                shadow_metrics=dossier_shadow_metrics,
                walkforward_result=dossier_wf_cached,
            )

        st.download_button(
            label="Export Executive Dossier PDF",
            data=_build_ips_dossier_pdf,
            file_name=f"Executive_Dossier_{client_name.replace(' ', '_')}_v{version_num}.pdf",
            mime="application/pdf",
            use_container_width=True,
            key="ips_top_dossier_pdf_btn",
        )

    # --- Executive KPI Strip ---
    gov_tier = governing_risk_tier(live_profile)
    high_cnt = sum(1 for c in live_conflicts if c.severity == "HIGH")
    med_cnt = sum(1 for c in live_conflicts if c.severity == "MEDIUM")
    has_advisory_warning = (high_cnt + med_cnt) > 0

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Portfolio Value", f"${live_profile.portfolio_value:,.0f}")
    m2.metric(
        "Governing Risk Tier",
        gov_tier,
        delta=f"Ability: {live_profile.risk_ability} / Will: {live_profile.risk_willingness}",
        delta_color="off",
    )
    m3.metric(
        "Active Bus Universe",
        f"{funnel.active_count} assets",
        delta=f"{len(funnel.core_etfs)} Core + {len(funnel.selected_satellites)} Sat",
        delta_color="off",
    )
    m4.metric(
        "Compiled Max Vol",
        f"{live_spec.max_volatility:.2%}" if live_spec.max_volatility else "Uncapped",
        delta=f"Liq ≥ {live_spec.min_liquidity_pct:.0%} · TAA ±{live_profile.taa_tilt_budget_pct:.0f}%",
        delta_color="off",
    )
    m5.metric(
        "Policy Conflicts",
        f"{len(live_conflicts)}",
        delta="Advisory Warning" if has_advisory_warning else "Aligned",
        delta_color="inverse" if has_advisory_warning else "off",
    )

    # --- Five Main Governance Tabs ---
    t_intake, t_diff, t_goals, t_rebal, t_pdf = st.tabs(
        [
            "1. IPS Studio & Live Funnel",
            "2. Version History & Diff",
            "3. Goal-Funding Monte Carlo",
            "4. Drift & Rebalancing",
            "5. Governance Spec & PDF",
        ]
    )

    # === TAB 1: SLIDER-FIRST IPS STUDIO, LIVE UNIVERSE FUNNEL & RISK GLIDEPATH ===
    with t_intake:
        # Live Side-by-Side Glass-Box Visuals
        v_left, v_right = st.columns([1.1, 1.0])
        with v_left:
            st.plotly_chart(plot_universe_funnel(funnel), theme="streamlit", width="stretch")
        with v_right:
            st.plotly_chart(plot_risk_glidepath(glidepath_df, live_profile), theme="streamlit", width="stretch")

        # Expandable Subtractive Funnel Audit Breakdown
        with st.expander(
            f"Inspect Funnel Breakdown — {funnel.active_count} Surviving · "
            f"{len(funnel.eligible_bench_equities)} Bench · "
            f"{sum(1 for a in funnel.audit_rows if a.status == 'FILTERED_OUT')} Filtered Out",
            expanded=False,
        ):
            stage_df = pd.DataFrame(
                [
                    {
                        "Stage": s.stage_name,
                        "Total Surviving": s.total_count,
                        "Core ETFs": s.etf_count,
                        "Equities": s.equity_count,
                        "Dropped Here": s.dropped_count,
                        "Gate Rule": s.description,
                    }
                    for s in funnel.stages
                ]
            )
            st.dataframe(stage_df, width="stretch", hide_index=True)

            filter_status = st.segmented_control(
                "Filter Per-Asset Audit Trail",
                options=["ALL", "CORE", "SELECTED_SATELLITE", "ELIGIBLE_BENCH", "FILTERED_OUT"],
                default="FILTERED_OUT",
                key=f"{prefix}_audit_filter",
            )
            rows_filtered = [
                a
                for a in funnel.audit_rows
                if filter_status in (None, "ALL") or a.status == filter_status
            ]
            if rows_filtered:
                audit_df = pd.DataFrame(
                    [
                        {
                            "Ticker": a.ticker,
                            "Name": a.name,
                            "Type": a.asset_type,
                            "Class": a.ips_asset_class,
                            "Market": a.market_label,
                            "Alpha Z": f"{a.composite_alpha_z:+.2f}" if a.composite_alpha_z is not None else "—",
                            "Credit Tier": a.distress_tier or "—",
                            "Status": a.status,
                            "Dropped At": a.dropped_at_stage or "—",
                            "Reason": a.reason,
                        }
                        for a in rows_filtered
                    ]
                )
                st.dataframe(audit_df, width="stretch", hide_index=True)

        st.markdown("#### Slider-First IPS Mandate Controls (Updates Funnel & Glidepath Live)")
        st.caption(
            "Adjust any risk, scope, credit-veto, or sleeve slider below to watch the 220-asset Signal Bus "
            "narrow in real time. Save as an immutable version when ready."
        )

        # Group 1: Horizon & Risk Budget | Group 2: Universe Funnel & Sleeve Controls | Group 3: Tactical & Friction
        g1, g2, g3 = st.columns(3)
        with g1:
            st.markdown("**1. Horizon & Risk Budget**")
            st.radio(
                "Horizon Structure",
                options=["FINITE", "PERPETUAL"],
                horizontal=True,
                key=f"{prefix}_horizon_type",
            )
            st.slider(
                "Time Horizon (Years)",
                min_value=1,
                max_value=40,
                key=f"{prefix}_horizon_years",
            )
            st.toggle(
                "Enable Finite De-Risking Glidepath",
                key=f"{prefix}_glidepath_enabled",
                disabled=(st.session_state.get(f"{prefix}_horizon_type") == "PERPETUAL"),
            )
            st.slider(
                "Target Annual Return (%)",
                min_value=1.0,
                max_value=25.0,
                step=0.25,
                format="%.2f%%",
                key=f"{prefix}_target_ret_pct",
            )
            st.slider(
                "Max Acceptable Drawdown (%)",
                min_value=5,
                max_value=50,
                step=1,
                format="%d%%",
                key=f"{prefix}_max_dd_pct",
            )
            ra_c, rw_c = st.columns(2)
            with ra_c:
                st.select_slider("Risk Ability", options=["Low", "Moderate", "High"], key=f"{prefix}_risk_ability")
            with rw_c:
                st.select_slider("Risk Willingness", options=["Low", "Moderate", "High"], key=f"{prefix}_risk_willingness")

        with g2:
            st.markdown("**2. Universe Funnel & Sleeve Controls**")
            st.multiselect(
                "Eligible Asset Classes",
                options=list(ALL_ASSET_CLASSES),
                key=f"{prefix}_eligible_ac",
            )
            st.multiselect(
                "Eligible Geographic Markets",
                options=list(ALL_MARKETS),
                key=f"{prefix}_eligible_mkt",
            )
            st.select_slider(
                "Credit Distress Veto Tier",
                options=["NONE", "DISTRESSED", "ELEVATED", "WATCH"],
                key=f"{prefix}_credit_veto",
                help="NONE allows all issuers; DISTRESSED/ELEVATED/WATCH also exclude UNSCORED issuers.",
            )
            st.slider(
                "Max Active Satellite Holdings",
                min_value=0,
                max_value=20,
                step=1,
                key=f"{prefix}_max_sat",
                help="0 = pure Core-ETF policy mandate.",
            )
            st.slider(
                "Satellite Sleeve Cap (%)",
                min_value=0.0,
                max_value=40.0,
                step=2.5,
                format="%.1f%%",
                key=f"{prefix}_sat_cap",
            )
            st.slider(
                "Min Factor Coverage Floor (%)",
                min_value=0.0,
                max_value=100.0,
                step=5.0,
                format="%.0f%%",
                key=f"{prefix}_min_cov",
            )

        with g3:
            st.markdown("**3. Tactical Budget & Execution Friction**")
            st.slider(
                "TAA Tilt Budget (±%)",
                min_value=0.0,
                max_value=15.0,
                step=1.0,
                format="±%.0f%%",
                key=f"{prefix}_taa_budget",
            )
            st.slider(
                "Rebalancing Drift Corridor (±%)",
                min_value=1.0,
                max_value=15.0,
                step=0.5,
                format="±%.1f%%",
                key=f"{prefix}_rebalance_band_pct",
            )
            st.slider(
                "No-Trade Buffer (%)",
                min_value=0.0,
                max_value=3.0,
                step=0.25,
                format="%.2f%%",
                key=f"{prefix}_no_trade_buf",
            )
            st.slider(
                "Estimated Slippage (bps)",
                min_value=0.0,
                max_value=50.0,
                step=1.0,
                format="%.0f bps",
                key=f"{prefix}_slippage_bps",
            )
            st.selectbox(
                "Rebalance Cadence",
                options=["Monthly", "Quarterly", "Threshold-Only"],
                key=f"{prefix}_cadence",
            )
            st.selectbox(
                "Governing Optimization Method",
                options=[m.value for m in SolverMethod],
                format_func=lambda k: SOLVER_DISPLAY_NAMES[SolverMethod(k)],
                key=f"{prefix}_opt_method",
            )
            st.selectbox(
                "Optimization Objective",
                options=["Max Sharpe", "Min Variance", "Target Return"],
                key=f"{prefix}_objective_mode",
            )

        with st.expander("Liquidity, Taxes, Exclusions, Milestones & Fiduciary Notes", expanded=False):
            ec1, ec2, ec3 = st.columns(3)
            with ec1:
                st.number_input("Portfolio Value ($)", min_value=10_000.0, step=50_000.0, key=f"{prefix}_port_value")
                st.number_input("12-Month Cash Need ($)", min_value=0.0, step=10_000.0, key=f"{prefix}_near_cash")
                st.slider("Emergency Reserve (%)", 0, 40, key=f"{prefix}_emergency_pct")
                st.number_input("Annual Contribution ($)", min_value=0.0, step=5_000.0, key=f"{prefix}_ann_contrib")
                st.number_input("Annual Withdrawal ($)", min_value=0.0, step=5_000.0, key=f"{prefix}_ann_withdraw")
            with ec2:
                st.selectbox("Investment Stage", options=["Accumulation", "Transition", "Distribution", "Perpetual"], key=f"{prefix}_inv_stage")
                st.selectbox("Account Tax Structure", options=["Taxable", "Tax-Deferred", "Tax-Exempt"], key=f"{prefix}_account_type")
                st.number_input("Marginal Tax Bracket (%)", min_value=0.0, max_value=55.0, step=1.0, key=f"{prefix}_tax_bracket_pct")
                st.slider("Single-Issuer Max Cap (%)", 15, 60, key=f"{prefix}_single_cap")
                st.number_input("Target Terminal Wealth ($)", min_value=0.0, step=100_000.0, key=f"{prefix}_target_terminal")
            with ec3:
                st.text_input("Excluded Tickers (comma-separated)", key=f"{prefix}_excluded_raw")
                st.text_input("Fallback Ticker Universe", key=f"{prefix}_universe_raw")
                cc1, cc2 = st.columns(2)
                with cc1:
                    st.text_input("Concentrated Ticker", key=f"{prefix}_conc_ticker")
                with cc2:
                    st.number_input("Concentrated Cap (%)", min_value=0.0, max_value=50.0, step=1.0, key=f"{prefix}_conc_cap")
                st.text_input("Legal / Regulatory Jurisdiction", key=f"{prefix}_jurisdiction")
                st.text_area("Liquidity Milestones (Year, Amount, Label)", height=72, key=f"{prefix}_milestones")
                st.text_area("Unique Fiduciary Notes", height=64, key=f"{prefix}_notes")

        st.markdown("#### Active Policy Conflict Audit")
        _render_conflict_banners(live_conflicts)

        # Save / Forward CTA Row
        act1, act2 = st.columns([1.4, 1.0])
        with act1:
            next_v = (versions[0].version_num + 1) if versions else 2
            save_clicked = st.button(
                f"Compile, Optimize SAA & Save Immutable IPS v{next_v}",
                type="primary",
                use_container_width=True,
                disabled=not db_available,
            )
            if save_clicked and db_available and client is not None:
                try:
                    profile_to_save = _build_live_profile_from_state()
                    # Sync balanced multi-asset universe from live funnel when available (>=2 assets)
                    if len(balanced_universe) >= 2:
                        profile_to_save = profile_to_save.model_copy(
                            update={"investment_universe": balanced_universe}
                        )
                    new_spec, new_conflicts = compile_ips_to_constraints(profile_to_save)
                    solved_weights, solve_msg = _solve_saa_weights(profile_to_save, new_spec, snapshot=snapshot)

                    with get_session() as s:
                        created = create_ips_version(
                            session=s,
                            client_id=client.id,
                            profile=profile_to_save,
                            spec=new_spec,
                            conflicts=new_conflicts,
                            target_weights=solved_weights,
                            status="active",
                        )
                    st.success(f"Saved immutable IPS v{created.version_num} to PostgreSQL. {solve_msg}")
                    st.rerun()
                except (DataValidationError, OptimizationError, ValueError, SQLAlchemyError) as save_exc:
                    st.error(f"Could not compile or save IPS version: {save_exc}")
        with act2:
            if st.button(
                "Inspect Signal Bus for This Mandate →",
                type="secondary",
                use_container_width=True,
                key="cta_stage2_bottom",
            ):
                st.switch_page("pages/signal_bus.py")

    # === TAB 2: VERSION HISTORY & SIDE-BY-SIDE DIFF ===
    with t_diff:
        if not versions:
            st.info("Connect PostgreSQL to inspect immutable IPS version history and v1 → v2 diffs.")
        else:
            st.markdown("#### Immutable IPS Version Ledger")
            ledger_df = pd.DataFrame(
                [
                    {
                        "Version": f"v{v.version_num}",
                        "Status": v.status.upper(),
                        "Created": v.created_at.strftime("%Y-%m-%d %H:%M UTC"),
                        "Risk Ability / Will": (
                            f"{v.rrttllu_json.get('risk_ability')} / {v.rrttllu_json.get('risk_willingness')}"
                        ),
                        "Target Return": f"{float(v.rrttllu_json.get('target_annual_return', 0)):.2%}",
                        "Credit Veto": v.rrttllu_json.get("credit_veto_tier", "ELEVATED"),
                        "Max Vol Cap": (
                            f"{float(v.compiled_constraints_json['max_volatility']):.2%}"
                            if v.compiled_constraints_json.get("max_volatility")
                            else "—"
                        ),
                        "Conflicts": len(v.conflict_flags or []),
                    }
                    for v in versions
                ]
            )
            st.dataframe(ledger_df, width="stretch", hide_index=True)

            if len(versions) < 2:
                st.info("Save a second IPS version in Tab 1 to inspect side-by-side v1 → v2 diffs.")
            else:
                st.markdown("#### Side-by-Side Version Comparison")
                d1, d2 = st.columns(2)
                with d1:
                    old_v_id = st.selectbox(
                        "Baseline Version",
                        options=[v.id for v in reversed(versions)],
                        format_func=lambda vid: f"v{next(x.version_num for x in versions if x.id == vid)}",
                        index=0,
                    )
                with d2:
                    new_v_id = st.selectbox(
                        "Comparison Version",
                        options=[v.id for v in versions],
                        format_func=lambda vid: f"v{next(x.version_num for x in versions if x.id == vid)}",
                        index=0,
                    )

                v_old = next(v for v in versions if v.id == old_v_id)
                v_new = next(v for v in versions if v.id == new_v_id)

                rrttllu_diffs = diff_rrttllu_profiles(v_old.rrttllu_json, v_new.rrttllu_json)
                spec_diffs = diff_rrttllu_profiles(
                    v_old.compiled_constraints_json, v_new.compiled_constraints_json
                )

                col_dl, col_dr = st.columns(2)
                with col_dl:
                    st.markdown(f"**RRTTLLU Mandate Changes (v{v_old.version_num} → v{v_new.version_num})**")
                    if rrttllu_diffs:
                        st.dataframe(pd.DataFrame(rrttllu_diffs), width="stretch", hide_index=True)
                    else:
                        st.caption("No RRTTLLU parameter changes between selected versions.")
                with col_dr:
                    st.markdown(f"**Compiled ConstraintSpec Changes (v{v_old.version_num} → v{v_new.version_num})**")
                    if spec_diffs:
                        st.dataframe(pd.DataFrame(spec_diffs), width="stretch", hide_index=True)
                    else:
                        st.caption("No compiled constraint changes between selected versions.")

                old_alloc = {a.ticker: float(a.target_weight) for a in v_old.target_allocations}
                new_alloc = {a.ticker: float(a.target_weight) for a in v_new.target_allocations}
                all_t = sorted(set(old_alloc) | set(new_alloc))
                alloc_diff_df = pd.DataFrame(
                    [
                        {
                            "Ticker": t,
                            f"v{v_old.version_num} Target": f"{old_alloc.get(t, 0.0):.2%}",
                            f"v{v_new.version_num} Target": f"{new_alloc.get(t, 0.0):.2%}",
                            "Shift": f"{new_alloc.get(t, 0.0) - old_alloc.get(t, 0.0):+.2%}",
                        }
                        for t in all_t
                    ]
                )
                st.markdown("**Strategic Asset Allocation Weight Shifts**")
                st.dataframe(alloc_diff_df, width="stretch", hide_index=True)

    # === TAB 3: GOAL-FUNDING MONTE CARLO ===
    with t_goals:
        default_ret_pct = min(max(round(live_profile.target_annual_return * 100.0, 2), 2.0), 15.0)
        default_vol_raw = live_spec.max_volatility if live_spec.max_volatility is not None else 0.14
        default_vol_pct = min(max(round(default_vol_raw * 100.0, 2), 4.0), 30.0)
        gm1, gm2, gm3 = st.columns(3)
        with gm1:
            sim_ret = st.slider(
                "Assumed Portfolio Return (%)",
                min_value=2.0,
                max_value=15.0,
                value=default_ret_pct,
                step=0.1,
                format="%.2f%%",
                key=f"goal_mc_ret_{state_key}",
            ) / 100.0
        with gm2:
            sim_vol = st.slider(
                "Assumed Portfolio Volatility (%)",
                min_value=4.0,
                max_value=30.0,
                value=default_vol_pct,
                step=0.05,
                format="%.2f%%",
                key=f"goal_mc_vol_{state_key}",
            ) / 100.0
        with gm3:
            sim_goal_wealth = st.number_input(
                "Target Terminal Wealth ($)",
                min_value=0.0,
                value=float(live_profile.target_terminal_wealth),
                step=100_000.0,
                key=f"goal_mc_target_wealth_{state_key}",
            )

        sim = run_goal_funding_monte_carlo(
            initial_wealth=live_profile.portfolio_value,
            expected_return=sim_ret,
            volatility=sim_vol,
            horizon_years=live_profile.horizon_years,
            annual_contribution=live_profile.annual_contribution,
            annual_withdrawal=live_profile.annual_withdrawal,
            inflation_rate=live_profile.inflation_assumption,
            milestones=live_profile.milestones,
            target_terminal_wealth=sim_goal_wealth,
            n_paths=3000,
        )

        gk1, gk2, gk3, gk4 = st.columns(4)
        gk1.metric("Probability of Goal Success", f"{sim.success_probability:.1%}")
        gk2.metric("Median Terminal Wealth (P50)", f"${sim.median_terminal_wealth:,.0f}")
        gk3.metric("Downside Stress (P10)", f"${sim.p10_terminal_wealth:,.0f}")
        gk4.metric("Upside Scenario (P90)", f"${sim.p90_terminal_wealth:,.0f}")

        st.plotly_chart(
            plot_goal_funding_fan(sim, target_terminal_wealth=sim_goal_wealth),
            theme="streamlit",
            width="stretch",
        )

        st.markdown("#### Advisory Sensitivity Levers (Impact on Goal Success %)")
        levers_df = pd.DataFrame(
            [
                {
                    "Advisory Lever": lv.lever_name,
                    "Adjustment Tested": lv.assumption_change,
                    "New Goal Success %": f"{lv.new_success_probability:.1%}",
                    "Impact (pp)": f"{lv.delta_percentage_points:+.1f} pp",
                }
                for lv in sim.sensitivity_levers
            ]
        )
        st.dataframe(levers_df, width="stretch", hide_index=True)

    # === TAB 4: DRIFT & REBALANCING ENGINE ===
    with t_rebal:
        if latest_snapshot is None:
            holdings_dict = (
                dict(fallback_preset.snapshot_holdings)
                if not db_available
                else {t: round(w * live_profile.portfolio_value, 2) for t, w in target_weights_map.items()}
            )
            if db_available:
                st.warning("No portfolio holdings snapshot recorded yet for this client.")
        else:
            holdings_dict = {k: float(v) for k, v in latest_snapshot.holdings_json.items()}
            st.caption(
                f"Latest Holdings Snapshot: **{latest_snapshot.as_of_date.isoformat()}** | "
                f"Market Value: **${float(latest_snapshot.total_value):,.2f}**"
            )

        if db_available and client is not None:
            with st.expander("Update / Record New Holdings Snapshot", expanded=False):
                all_snap_tickers = sorted(set(holdings_dict.keys()) | set(target_weights_map.keys()))
                with st.form(f"snapshot_form_{client.id}"):
                    snap_date = st.date_input("As-of Date", value=date.today())
                    edited_holdings: dict[str, float] = {}
                    cols = st.columns(min(4, max(len(all_snap_tickers), 1)))
                    for idx, t in enumerate(all_snap_tickers):
                        with cols[idx % len(cols)]:
                            edited_holdings[t] = st.number_input(
                                f"{t} ($)",
                                min_value=0.0,
                                value=float(holdings_dict.get(t, 0.0)),
                                step=10_000.0,
                                key=f"snap_{client.id}_{t}",
                            )
                    if st.form_submit_button("Save Snapshot to PostgreSQL", use_container_width=True):
                        try:
                            with get_session() as s:
                                save_portfolio_snapshot(s, client.id, snap_date, edited_holdings)
                            st.success("Saved new holdings snapshot.")
                            st.rerun()
                        except Exception as snap_exc:
                            st.error(f"Snapshot error: {snap_exc}")

        custom_bands = {r["ticker"]: (r["min_band"], r["max_band"]) for r in alloc_rows}
        rebal_plan = compute_drift_and_rebalance(
            holdings_values=holdings_dict,
            target_weights=target_weights_map,
            rebalance_band_pct=live_spec.rebalance_band_pct,
            custom_bands=custom_bands,
            constraint_spec=live_spec,
            tax_bracket=live_profile.tax_bracket if live_profile.account_type == "Taxable" else 0.0,
        )

        rk1, rk2, rk3, rk4 = st.columns(4)
        rk1.metric("Snapshot Market Value", f"${rebal_plan.total_value:,.0f}")
        rk2.metric(
            "Max Absolute Drift",
            f"{rebal_plan.max_drift_pct:.2%}",
            delta="BREACHED" if rebal_plan.needs_rebalance else "Within Corridors",
            delta_color="inverse" if rebal_plan.needs_rebalance else "normal",
        )
        rk3.metric("Breached Positions", f"{len(rebal_plan.breached_tickers)}")
        rk4.metric("One-Way Turnover", f"{rebal_plan.turnover_pct:.2%}")

        st.plotly_chart(plot_drift_corridors(rebal_plan), theme="streamlit", width="stretch")

        st.markdown("#### Recommended Rebalance Trade Blotter")
        blotter_df = pd.DataFrame(
            [
                {
                    "Ticker": o.ticker,
                    "Status": "BREACH" if o.breached_band else "OK",
                    "Current ($)": f"${o.current_value:,.0f}",
                    "Current %": f"{o.current_weight:.2%}",
                    "Target %": f"{o.target_weight:.2%}",
                    "Corridor": f"[{o.min_band:.1%}, {o.max_band:.1%}]",
                    "Drift": f"{o.drift_pct:+.2%}",
                    "Action": o.action,
                    "Trade ($)": f"${o.trade_value:,.0f}" if o.trade_value > 0 else "—",
                    "Tax Guidance": o.estimated_tax_note,
                }
                for o in rebal_plan.orders
            ]
        )
        st.dataframe(blotter_df, width="stretch", hide_index=True)

        if db_available and latest_snapshot is not None and client is not None and active_version is not None:
            if st.button("Record Rebalance Event to PostgreSQL Audit Log", type="secondary"):
                with get_session() as s:
                    record_rebalance_event(
                        session=s,
                        client_id=client.id,
                        ips_version_id=active_version.id,
                        snapshot_id=latest_snapshot.id,
                        plan=rebal_plan,
                    )
                st.success("Recorded rebalance event to PostgreSQL governance ledger.")
                st.rerun()

        if rebalance_history:
            st.markdown("#### Rebalance Governance Audit Log")
            ev_df = pd.DataFrame(
                [
                    {
                        "Event ID": ev.id,
                        "Timestamp": ev.created_at.strftime("%Y-%m-%d %H:%M UTC"),
                        "IPS Version ID": ev.ips_version_id,
                        "Max Drift": f"{float(ev.max_drift_pct):.2%}",
                        "Orders Generated": sum(1 for o in ev.trades_json if o.get("action") != "HOLD"),
                    }
                    for ev in rebalance_history
                ]
            )
            st.dataframe(ev_df, width="stretch", hide_index=True)

    # === TAB 5: GOVERNANCE PDF & COMPILED SPEC ===
    with t_pdf:
        p_left, p_right = st.columns([1.2, 1.0])
        with p_left:
            st.markdown("#### Strategic Asset Allocation & Corridors")
            saa_weights = pd.Series(target_weights_map)
            st.plotly_chart(
                plot_ips_weights(
                    weights=saa_weights,
                    min_weight=live_spec.default_min_weight,
                    max_weight=live_spec.default_max_weight,
                    title=f"IPS v{version_num} Strategic Asset Allocation",
                ),
                theme="streamlit",
                width="stretch",
            )
        with p_right:
            st.markdown("#### Compiled `ConstraintSpec` Contract (JSON)")
            st.json(live_spec.model_dump(mode="json"))

        dl_c1, dl_c2 = st.columns(2)
        with dl_c1:
            st.download_button(
                label=f"Export Executive Dossier PDF (4-Stage, v{version_num})",
                data=_build_ips_dossier_pdf,
                file_name=f"Executive_Dossier_{client_name.replace(' ', '_')}_v{version_num}.pdf",
                mime="application/pdf",
                type="primary",
                use_container_width=True,
                key="tab5_dossier_download",
            )
        with dl_c2:
            st.download_button(
                label=f"Download Classic Governance IPS PDF (v{version_num})",
                data=pdf_bytes,
                file_name=f"IPS_{client_name.replace(' ', '_')}_v{version_num}.pdf",
                mime="application/pdf",
                type="secondary",
                use_container_width=True,
                key="tab5_pdf_download",
            )


render_ips_workbench()
