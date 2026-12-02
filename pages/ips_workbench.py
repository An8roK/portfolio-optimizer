"""IPS Governance & Advisory Suite (default route '/' and '/ips')."""

from __future__ import annotations

from datetime import date

import pandas as pd
import streamlit as st
from sqlalchemy.exc import SQLAlchemyError

from core.engine.contracts import ConstraintSpec
from core.engine.data import DataValidationError, parse_tickers
from core.engine.optimizer import (
    OptimizationError,
    compute_return_stats,
    optimize_from_constraint_spec,
)
from core.ips.compiler import compile_ips_to_constraints, governing_risk_tier
from core.ips.goals import run_goal_funding_monte_carlo
from core.ips.intake import (
    ConflictFlag,
    LiquidityMilestone,
    RRTTLLUProfile,
    diff_rrttllu_profiles,
)
from core.ips.pdf_export import generate_ips_pdf
from core.ips.rebalancer import compute_drift_and_rebalance
from db.repository import (
    create_client,
    create_ips_version,
    get_client,
    get_latest_snapshot,
    list_clients,
    list_ips_versions,
    list_rebalance_events,
    record_rebalance_event,
    save_portfolio_snapshot,
)
from db.seed import seed_database
from db.session import DatabaseConfigError, get_session
from ui.cache import load_market_data
from ui.charts import plot_drift_corridors, plot_goal_funding_fan, plot_ips_weights


def _render_conflict_banners(conflicts: list[ConflictFlag]) -> None:
    if not conflicts:
        st.success("No material RRTTLLU policy conflicts detected. Compiled IPS is internally consistent.")
        return
    for flag in conflicts:
        body = f"**[{flag.severity}] {flag.title}** ({flag.category})  \n{flag.detail}  \n*Recommendation:* {flag.recommendation}"
        if flag.severity == "HIGH":
            st.error(body)
        elif flag.severity == "MEDIUM":
            st.warning(body)
        else:
            st.info(body)


def _solve_saa_weights(profile: RRTTLLUProfile, spec: ConstraintSpec) -> tuple[dict[str, float], str]:
    """Solve Strategic Asset Allocation weights via live engine, with graceful offline fallback."""
    eligible = spec.effective_tickers()
    if len(eligible) < 2:
        raise OptimizationError("At least 2 non-excluded tickers are required to solve an SAA.")

    try:
        bundle, _ = load_market_data(tuple(spec.tickers), lookback_years=spec.lookback_years)
        stats = compute_return_stats(bundle.asset_prices, use_ledoit_wolf=spec.use_ledoit_wolf)
        result = optimize_from_constraint_spec(stats=stats, spec=spec)
        weights = {t: round(float(w), 6) for t, w in result.weights.items() if float(w) > 1e-5}
        return weights, f"Solved via SLSQP ({result.name}, Sharpe {result.sharpe_ratio:.2f}, Vol {result.volatility:.1%})"
    except (DataValidationError, OptimizationError) as exc:
        # Deterministic equal-weight fallback over eligible assets if market data or strict cap blocks solve.
        eq = round(1.0 / len(eligible), 6)
        weights = {t: eq for t in eligible}
        return weights, f"Used equal-weight fallback across eligible assets ({exc})"


def _estimate_saa_return_vol(
    spec: ConstraintSpec,
    target_weights: dict[str, float],
) -> tuple[float, float]:
    """Estimate annualized expected return & volatility for Goal-Funding Monte Carlo."""
    try:
        tickers = [t for t, w in target_weights.items() if w > 0]
        if len(tickers) >= 2:
            bundle, _ = load_market_data(tuple(tickers), lookback_years=spec.lookback_years)
            stats = compute_return_stats(bundle.asset_prices, use_ledoit_wolf=True)
            w = pd.Series(target_weights).reindex(stats.tickers).fillna(0.0).to_numpy(dtype=float)
            w = w / max(w.sum(), 1e-12)
            exp_ret = float(w @ stats.mean_returns.to_numpy(dtype=float))
            vol = float((w @ stats.cov_matrix.to_numpy(dtype=float) @ w) ** 0.5)
            # Cap extreme historical trailing returns conservatively for multi-decade planning.
            return min(max(exp_ret, 0.03), 0.14), min(max(vol, 0.05), 0.30)
    except Exception:
        pass
    # Sensible institutional fallback if Yahoo Finance is unreachable.
    return 0.075, min(spec.max_volatility or 0.14, 0.18)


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


def render_ips_workbench() -> None:
    st.title("IPS Governance & Advisory Suite")
    st.caption(
        "PostgreSQL-backed Investment Policy Statement compiler, immutable version control, "
        "goal-funding Monte Carlo, corridor drift rebalancing, and fiduciary PDF reporting."
    )

    # --- Load Clients from PostgreSQL ---
    try:
        with get_session() as session:
            clients = list_clients(session)
            if not clients:
                seed_database()
                clients = list_clients(session)
    except (DatabaseConfigError, SQLAlchemyError) as exc:
        st.error(f"PostgreSQL OLTP connection unavailable: {exc}")
        st.info(
            "Configure `DATABASE_URL` in `.env` (pointing to Cloud SQL Auth Proxy or PostgreSQL) "
            "and run `alembic upgrade head`. You can still use the standalone Quantitative Optimizer Sandbox."
        )
        if st.button("Open Standalone Quantitative Optimizer Sandbox →", type="primary"):
            st.switch_page("pages/quant_sandbox.py")
        st.stop()

    # --- Sidebar Client & Version Controls ---
    with st.sidebar:
        st.header("Client Portfolio Governance")

        client_options = {c.id: f"{c.name} — {c.persona_tag}" for c in clients}
        selected_client_id = st.selectbox(
            "Active Client Mandate",
            options=list(client_options.keys()),
            format_func=lambda cid: client_options[cid],
        )

        # Create New Client Form
        with st.expander("+ Create New Client", expanded=False):
            with st.form("new_client_form", clear_on_submit=True):
                new_name = st.text_input("Client / Entity Name", placeholder="e.g., Jordan Patel Family Trust")
                new_tag = st.text_input("Persona Tag", value="HNW Individual • Growth")
                new_tax = st.number_input("Tax Bracket (%)", min_value=0.0, max_value=55.0, value=32.0, step=1.0)
                new_horizon = st.number_input("Time Horizon (Years)", min_value=1, max_value=50, value=15, step=1)
                new_val = st.number_input("Initial Portfolio ($)", min_value=10_000.0, value=1_000_000.0, step=50_000.0)
                if st.form_submit_button("Create Client & Initial v1 IPS", use_container_width=True):
                    if not new_name.strip():
                        st.error("Client name is required.")
                    else:
                        try:
                            starter_profile = RRTTLLUProfile(
                                tax_bracket=new_tax / 100.0,
                                horizon_years=int(new_horizon),
                                portfolio_value=float(new_val),
                                investment_universe=["VTI", "VXUS", "BND", "SGOV", "GLD"],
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
                            st.success(f"Created client '{new_name}' with IPS v1.")
                            st.rerun()
                        except Exception as create_exc:
                            st.error(f"Could not create client: {create_exc}")

    # Load full active client state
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
        st.divider()
        if st.button("Open in Quant Sandbox →", type="secondary", use_container_width=True, key="sidebar_handoff"):
            st.switch_page(
                "pages/quant_sandbox.py",
                query_params={"ips_version_id": str(selected_version_id)},
            )

    active_version = next(v for v in versions if v.id == selected_version_id)
    profile = RRTTLLUProfile.model_validate(active_version.rrttllu_json)
    spec = ConstraintSpec.model_validate(active_version.compiled_constraints_json)
    conflicts = [ConflictFlag.model_validate(c) for c in (active_version.conflict_flags or [])]
    alloc_rows = [
        {
            "ticker": a.ticker,
            "target_weight": float(a.target_weight),
            "min_band": float(a.min_band),
            "max_band": float(a.max_band),
        }
        for a in active_version.target_allocations
    ]
    target_weights_map = {r["ticker"]: r["target_weight"] for r in alloc_rows}

    # --- Top Mandate Header & Quick Handoff Bar ---
    h_left, h_mid, h_right = st.columns([3.2, 1.4, 1.4])
    with h_left:
        st.subheader(f"{client.name}  ·  IPS v{active_version.version_num} ({active_version.status.upper()})")
        st.caption(f"{client.persona_tag}  |  {profile.jurisdiction}")
    with h_mid:
        if st.button("Open in Quant Sandbox →", type="primary", use_container_width=True, key="top_handoff"):
            st.switch_page(
                "pages/quant_sandbox.py",
                query_params={"ips_version_id": str(active_version.id)},
            )
    with h_right:
        pdf_bytes = generate_ips_pdf(
            client_name=client.name,
            persona_tag=client.persona_tag,
            version_num=active_version.version_num,
            status=active_version.status,
            profile=profile,
            spec=spec,
            conflicts=conflicts,
            target_allocations=alloc_rows,
        )
        st.download_button(
            label="Export IPS PDF",
            data=pdf_bytes,
            file_name=f"IPS_{client.name.replace(' ', '_')}_v{active_version.version_num}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    # --- KPI Strip ---
    gov_tier = governing_risk_tier(profile)
    high_cnt = sum(1 for c in conflicts if c.severity == "HIGH")
    med_cnt = sum(1 for c in conflicts if c.severity == "MEDIUM")
    has_advisory_warning = (high_cnt + med_cnt) > 0

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Portfolio Value", f"${profile.portfolio_value:,.0f}")
    m2.metric(
        "Governing Risk Tier",
        gov_tier,
        delta=f"Ability: {profile.risk_ability} / Will: {profile.risk_willingness}",
        delta_color="off",
        delta_arrow="off",
    )
    m3.metric("Compiled Max Vol", f"{spec.max_volatility:.2%}" if spec.max_volatility else "Uncapped")
    m4.metric(
        "Liquidity Floor",
        f"{spec.min_liquidity_pct:.1%}",
        delta=f"Band ±{spec.rebalance_band_pct:.1%}",
        delta_color="off",
        delta_arrow="off",
    )
    m5.metric(
        "Policy Conflicts",
        f"{len(conflicts)}",
        delta="Advisory Warning" if has_advisory_warning else "Aligned",
        delta_color="orange" if has_advisory_warning else "off",
        delta_arrow="off",
    )

    # --- Five Main Governance Tabs ---
    t_intake, t_diff, t_goals, t_rebal, t_pdf = st.tabs(
        [
            "1. RRTTLLU Intake & Compile",
            "2. Version History & Diff",
            "3. Goal-Funding Monte Carlo",
            "4. Drift & Rebalancing",
            "5. Governance Spec & PDF",
        ]
    )

    # === TAB 1: RRTTLLU INTAKE, CONFLICT DETECTOR & COMPILER ===
    with t_intake:
        st.markdown("#### Active Policy Conflict Audit")
        _render_conflict_banners(conflicts)

        st.markdown("#### Edit RRTTLLU Mandate & Compile New Immutable IPS Version")
        with st.form(f"rrttllu_form_{active_version.id}"):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**R — Return & Risk**")
                target_ret_pct = st.number_input(
                    "Target Annual Return (%)",
                    min_value=1.0,
                    max_value=25.0,
                    value=round(profile.target_annual_return * 100.0, 2),
                    step=0.25,
                )
                objective_mode = st.selectbox(
                    "Optimization Objective",
                    options=["Max Sharpe", "Min Variance", "Target Return"],
                    index=["Max Sharpe", "Min Variance", "Target Return"].index(profile.objective_mode),
                )
                risk_ability = st.selectbox(
                    "Risk Ability (Balance Sheet)",
                    options=["Low", "Moderate", "High"],
                    index=["Low", "Moderate", "High"].index(profile.risk_ability),
                )
                risk_willingness = st.selectbox(
                    "Risk Willingness (Behavioral)",
                    options=["Low", "Moderate", "High"],
                    index=["Low", "Moderate", "High"].index(profile.risk_willingness),
                )
                max_dd_pct = st.slider(
                    "Max Acceptable Drawdown (%)",
                    min_value=5,
                    max_value=50,
                    value=int(round(profile.max_acceptable_drawdown * 100)),
                )

            with c2:
                st.markdown("**T & T — Horizon & Taxes**")
                horizon_years = st.slider("Time Horizon (Years)", 1, 40, int(profile.horizon_years))
                inv_stage = st.selectbox(
                    "Investment Stage",
                    options=["Accumulation", "Transition", "Distribution", "Perpetual"],
                    index=["Accumulation", "Transition", "Distribution", "Perpetual"].index(profile.investment_stage),
                )
                account_type = st.selectbox(
                    "Account Tax Structure",
                    options=["Taxable", "Tax-Deferred", "Tax-Exempt"],
                    index=["Taxable", "Tax-Deferred", "Tax-Exempt"].index(profile.account_type),
                )
                tax_bracket_pct = st.number_input(
                    "Marginal Tax Bracket (%)",
                    min_value=0.0,
                    max_value=55.0,
                    value=round(profile.tax_bracket * 100.0, 1),
                    step=1.0,
                )
                rebalance_band_pct = st.slider(
                    "Rebalancing Drift Corridor (±%)",
                    min_value=1.0,
                    max_value=15.0,
                    value=round(profile.rebalance_band_pct * 100.0, 1),
                    step=0.5,
                )

            with c3:
                st.markdown("**L — Liquidity & Cash Flows**")
                port_value = st.number_input(
                    "Portfolio Value ($)",
                    min_value=10_000.0,
                    value=float(profile.portfolio_value),
                    step=50_000.0,
                )
                near_cash = st.number_input(
                    "12-Month Cash Need ($)",
                    min_value=0.0,
                    value=float(profile.near_term_cash_need_12m),
                    step=10_000.0,
                )
                emergency_pct = st.slider(
                    "Emergency Liquid Reserve (%)",
                    min_value=0,
                    max_value=40,
                    value=int(round(profile.emergency_reserve_pct * 100)),
                )
                ann_contrib = st.number_input(
                    "Annual Contribution ($)",
                    min_value=0.0,
                    value=float(profile.annual_contribution),
                    step=5_000.0,
                )
                ann_withdraw = st.number_input(
                    "Annual Withdrawal ($)",
                    min_value=0.0,
                    value=float(profile.annual_withdrawal),
                    step=5_000.0,
                )

            st.divider()
            u1, u2 = st.columns(2)
            with u1:
                st.markdown("**L & U — Universe, Exclusions & Concentration**")
                universe_raw = st.text_input(
                    "Eligible Ticker Universe",
                    value=", ".join(profile.investment_universe),
                )
                excluded_raw = st.text_input(
                    "Excluded Tickers (ESG / Employer Lockout)",
                    value=", ".join(profile.excluded_tickers),
                )
                conc_col1, conc_col2 = st.columns(2)
                with conc_col1:
                    conc_ticker = st.text_input(
                        "Concentrated Stock Ticker",
                        value=profile.concentrated_holding_ticker or "",
                    )
                with conc_col2:
                    conc_cap_pct = st.number_input(
                        "Concentrated Cap (%)",
                        min_value=0.0,
                        max_value=50.0,
                        value=round((profile.concentrated_holding_max_pct or 0.15) * 100.0, 1),
                        step=1.0,
                    )
                single_issuer_pct = st.slider(
                    "Single-Issuer Max Cap (%)",
                    min_value=15,
                    max_value=60,
                    value=int(round(profile.single_issuer_cap * 100)),
                )

            with u2:
                st.markdown("**Milestones, Legal & Unique Notes**")
                jurisdiction = st.text_input("Legal / Regulatory Jurisdiction", value=profile.jurisdiction)
                milestones_raw = st.text_area(
                    "Liquidity Milestones (Year, Amount, Label — one per line)",
                    value=_format_milestones_text(profile.milestones),
                    height=84,
                )
                target_terminal = st.number_input(
                    "Target Terminal Wealth Goal ($)",
                    min_value=0.0,
                    value=float(profile.target_terminal_wealth),
                    step=100_000.0,
                )
                unique_notes = st.text_area("Unique Circumstances / Fiduciary Notes", value=profile.unique_notes, height=68)

            submitted = st.form_submit_button(
                f"Compile, Optimize SAA & Save Immutable IPS v{versions[0].version_num + 1}",
                type="primary",
                use_container_width=True,
            )

            if submitted:
                try:
                    parsed_universe = parse_tickers(universe_raw)
                    parsed_excluded = (
                        [t.strip().upper() for t in excluded_raw.replace(";", ",").split(",") if t.strip()]
                        if excluded_raw.strip()
                        else []
                    )
                    updated_profile = RRTTLLUProfile(
                        target_annual_return=target_ret_pct / 100.0,
                        income_need_annual=ann_withdraw,
                        inflation_assumption=profile.inflation_assumption,
                        objective_mode=objective_mode,
                        risk_ability=risk_ability,
                        risk_willingness=risk_willingness,
                        max_acceptable_drawdown=max_dd_pct / 100.0,
                        horizon_years=int(horizon_years),
                        investment_stage=inv_stage,
                        milestones=_parse_milestones_text(milestones_raw),
                        tax_bracket=tax_bracket_pct / 100.0,
                        account_type=account_type,
                        portfolio_value=float(port_value),
                        annual_contribution=float(ann_contrib),
                        annual_withdrawal=float(ann_withdraw),
                        near_term_cash_need_12m=float(near_cash),
                        emergency_reserve_pct=emergency_pct / 100.0,
                        jurisdiction=jurisdiction.strip() or profile.jurisdiction,
                        single_issuer_cap=single_issuer_pct / 100.0,
                        investment_universe=parsed_universe,
                        excluded_tickers=parsed_excluded,
                        concentrated_holding_ticker=conc_ticker.strip().upper() or None,
                        concentrated_holding_max_pct=(conc_cap_pct / 100.0) if conc_ticker.strip() else None,
                        rebalance_band_pct=rebalance_band_pct / 100.0,
                        target_terminal_wealth=float(target_terminal),
                        risk_free_rate=profile.risk_free_rate,
                        lookback_years=profile.lookback_years,
                        unique_notes=unique_notes.strip(),
                    )
                    new_spec, new_conflicts = compile_ips_to_constraints(updated_profile)
                    solved_weights, solve_msg = _solve_saa_weights(updated_profile, new_spec)

                    with get_session() as s:
                        created = create_ips_version(
                            session=s,
                            client_id=client.id,
                            profile=updated_profile,
                            spec=new_spec,
                            conflicts=new_conflicts,
                            target_weights=solved_weights,
                            status="active",
                        )
                    st.success(f"Saved immutable IPS v{created.version_num} to PostgreSQL. {solve_msg}")
                    st.rerun()
                except (DataValidationError, OptimizationError, ValueError, SQLAlchemyError) as save_exc:
                    st.error(f"Could not compile or save IPS version: {save_exc}")

    # === TAB 2: VERSION HISTORY & SIDE-BY-SIDE DIFF ===
    with t_diff:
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
                    format_func=lambda vid: version_labels[vid],
                    index=0,
                )
            with d2:
                new_v_id = st.selectbox(
                    "Comparison Version",
                    options=[v.id for v in versions],
                    format_func=lambda vid: version_labels[vid],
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

            # Allocation diff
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
        default_ret_pct = min(max(round(profile.target_annual_return * 100.0, 2), 2.0), 15.0)
        default_vol_raw = spec.max_volatility if spec.max_volatility is not None else 0.14
        default_vol_pct = min(max(round(default_vol_raw * 100.0, 2), 4.0), 30.0)
        g1, g2, g3 = st.columns(3)
        with g1:
            sim_ret = st.slider(
                "Assumed Portfolio Return (%)",
                min_value=2.0,
                max_value=15.0,
                value=default_ret_pct,
                step=0.1,
                format="%.2f%%",
                key=f"goal_mc_ret_{active_version.id}",
            ) / 100.0
        with g2:
            sim_vol = st.slider(
                "Assumed Portfolio Volatility (%)",
                min_value=4.0,
                max_value=30.0,
                value=default_vol_pct,
                step=0.05,
                format="%.2f%%",
                key=f"goal_mc_vol_{active_version.id}",
            ) / 100.0
        with g3:
            sim_goal_wealth = st.number_input(
                "Target Terminal Wealth ($)",
                min_value=0.0,
                value=float(profile.target_terminal_wealth),
                step=100_000.0,
                key=f"goal_mc_target_wealth_{active_version.id}",
            )

        sim = run_goal_funding_monte_carlo(
            initial_wealth=profile.portfolio_value,
            expected_return=sim_ret,
            volatility=sim_vol,
            horizon_years=profile.horizon_years,
            annual_contribution=profile.annual_contribution,
            annual_withdrawal=profile.annual_withdrawal,
            inflation_rate=profile.inflation_assumption,
            milestones=profile.milestones,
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
            st.warning("No portfolio holdings snapshot recorded yet for this client.")
            holdings_dict = {t: round(w * profile.portfolio_value, 2) for t, w in target_weights_map.items()}
        else:
            holdings_dict = {k: float(v) for k, v in latest_snapshot.holdings_json.items()}
            st.caption(
                f"Latest Holdings Snapshot: **{latest_snapshot.as_of_date.isoformat()}** | "
                f"Market Value: **${float(latest_snapshot.total_value):,.2f}**"
            )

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
            rebalance_band_pct=spec.rebalance_band_pct,
            custom_bands=custom_bands,
            constraint_spec=spec,
            tax_bracket=profile.tax_bracket if profile.account_type == "Taxable" else 0.0,
        )

        rk1, rk2, rk3, rk4 = st.columns(4)
        rk1.metric("Snapshot Market Value", f"${rebal_plan.total_value:,.0f}")
        rk2.metric(
            "Max Absolute Drift",
            f"{rebal_plan.max_drift_pct:.2%}",
            delta="BREACHED" if rebal_plan.needs_rebalance else "Within Corridors",
            delta_color="red" if rebal_plan.needs_rebalance else "green",
            delta_arrow="off",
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

        if latest_snapshot is not None:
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
                    min_weight=spec.default_min_weight,
                    max_weight=spec.default_max_weight,
                    title=f"IPS v{active_version.version_num} Strategic Asset Allocation",
                ),
                theme="streamlit",
                width="stretch",
            )
        with p_right:
            st.markdown("#### Compiled `ConstraintSpec` Contract (JSON)")
            st.json(spec.model_dump(mode="json"))

        st.download_button(
            label=f"Download Full Governance IPS PDF (v{active_version.version_num})",
            data=pdf_bytes,
            file_name=f"IPS_{client.name.replace(' ', '_')}_v{active_version.version_num}.pdf",
            mime="application/pdf",
            type="primary",
            key="tab5_pdf_download",
        )


render_ips_workbench()
