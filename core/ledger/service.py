"""Decision governance commit facade and idempotent quarterly showcase ledger seeder."""

from __future__ import annotations

from datetime import date
from typing import Any, Callable

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session

from core.engine.data import BENCHMARK_TICKER, fetch_price_history_raw
from core.ledger.contracts import DecisionProposal, ShadowNavMetrics
from core.ledger.simulator import (
    OVERRIDE_THRESHOLD_L1,
    compute_override_l1_delta,
    generate_paper_trades,
    simulate_three_curve_shadow_nav,
)
from db.models import Client, DecisionRecord
from db.repository import (
    create_decision_with_trades,
    list_decisions_for_client,
    list_ips_versions,
    upsert_shadow_nav_series,
)

PriceFetcher = Callable[[tuple[str, ...], int], pd.DataFrame]


def _validate_simplex(weights: dict[str, float], label: str) -> None:
    if not weights:
        raise ValueError(f"{label} weights cannot be empty.")
    for t, w in weights.items():
        if w < -1e-6 or w > 1.0 + 1e-6:
            raise ValueError(f"{label} weight for {t} ({w:.4f}) must lie within [0, 1].")
    total = float(sum(weights.values()))
    if abs(total - 1.0) > 1e-3:
        raise ValueError(f"{label} weights must sum to 100.0% (±0.1%), got {total:.2%}.")


def _latest_prices_map(price_history_df: pd.DataFrame, as_of: date) -> dict[str, float]:
    if price_history_df is None or price_history_df.empty:
        return {}
    px = price_history_df.copy()
    px.index = pd.to_datetime(px.index).tz_localize(None)
    px = px.sort_index().ffill().bfill()
    sub = px.loc[px.index <= pd.Timestamp(as_of)]
    row = sub.iloc[-1] if not sub.empty else px.iloc[-1]
    return {str(k).upper(): float(v) for k, v in row.items() if pd.notna(v) and float(v) > 0}


def commit_decision(
    session: Session,
    proposal: DecisionProposal,
    price_history_df: pd.DataFrame,
    spy_series: pd.Series,
) -> tuple[DecisionRecord, ShadowNavMetrics]:
    """Validate governance rules, persist DecisionRecord + PaperTrades, and update 3-curve Shadow NAV."""
    _validate_simplex(proposal.policy_saa_weights, "Policy SAA")
    _validate_simplex(proposal.system_optimal_weights, "Pure System Optimal")
    _validate_simplex(proposal.approved_weights, "Approved")

    override_l1 = compute_override_l1_delta(
        proposal.system_optimal_weights,
        proposal.approved_weights,
    )
    override_flag = override_l1 > OVERRIDE_THRESHOLD_L1
    thesis_clean = proposal.override_thesis.strip()

    if override_flag and not thesis_clean:
        raise ValueError(
            f"Override governance requires a written thesis whenever discretionary weights depart "
            f"from Pure System Optimal by more than {OVERRIDE_THRESHOLD_L1:.1%} "
            f"(current one-way L1 delta: {override_l1:.2%})."
        )

    existing_decisions = list_decisions_for_client(session, proposal.client_id)
    prior_weights = (
        dict(existing_decisions[0].approved_weights_json)
        if existing_decisions
        else dict(proposal.policy_saa_weights)
    )

    latest_px = _latest_prices_map(price_history_df, proposal.decision_date)
    paper_trades = generate_paper_trades(
        prior_weights=prior_weights,
        approved_weights=proposal.approved_weights,
        portfolio_value_usd=proposal.portfolio_value_usd,
        slippage_bps=proposal.est_slippage_bps,
        no_trade_buffer_pct=proposal.no_trade_buffer_pct,
        latest_prices=latest_px,
        trade_date=proposal.decision_date,
    )
    est_friction_bps = round(sum(tr.est_slippage_bps for tr in paper_trades), 4)

    record = create_decision_with_trades(
        session=session,
        client_id=proposal.client_id,
        ips_version_id=proposal.ips_version_id,
        decision_date=proposal.decision_date,
        solver_method=proposal.solver_method,
        signal_as_of_date=proposal.signal_as_of_date,
        signal_snapshot_json=proposal.signal_snapshot_summary,
        policy_saa_weights=proposal.policy_saa_weights,
        system_optimal_weights=proposal.system_optimal_weights,
        approved_weights=proposal.approved_weights,
        override_flag=override_flag,
        override_l1_delta=override_l1,
        override_thesis=thesis_clean,
        est_friction_bps=est_friction_bps,
        portfolio_value_usd=proposal.portfolio_value_usd,
        trades=[tr.model_dump() for tr in paper_trades],
    )

    all_decisions = list_decisions_for_client(session, proposal.client_id)
    nav_df, metrics = simulate_three_curve_shadow_nav(
        decisions=all_decisions,
        price_history_df=price_history_df,
        spy_series=spy_series,
        initial_nav=100.0,
        slippage_bps=proposal.est_slippage_bps,
    )
    if not nav_df.empty:
        upsert_shadow_nav_series(session, proposal.client_id, nav_df.to_dict(orient="records"))

    return record, metrics


def recompute_client_shadow_nav(
    session: Session,
    client_id: int,
    price_history_df: pd.DataFrame,
    spy_series: pd.Series,
    slippage_bps: float = 10.0,
) -> tuple[pd.DataFrame, ShadowNavMetrics]:
    """Recompute and upsert mark-to-market 3-curve Shadow NAV through the latest available market close."""
    all_decisions = list_decisions_for_client(session, client_id)
    if not all_decisions:
        return pd.DataFrame(), ShadowNavMetrics()
    nav_df, metrics = simulate_three_curve_shadow_nav(
        decisions=all_decisions,
        price_history_df=price_history_df,
        spy_series=spy_series,
        initial_nav=100.0,
        slippage_bps=slippage_bps,
    )
    if not nav_df.empty:
        upsert_shadow_nav_series(session, client_id, nav_df.to_dict(orient="records"))
    return nav_df, metrics


def _build_showcase_schedules() -> dict[str, list[dict[str, Any]]]:
    """Four authentic 2025-2026 quarterly checkpoints for Maya Chen, Devon Brooks, and Robert & Elena Vance."""
    return {
        "Maya Chen": [
            {
                "decision_date": date(2025, 3, 3),
                "solver_method": "bl_mvo",
                "portfolio_value_usd": 3_200_000.0,
                "slippage_bps": 10.0,
                "signal_as_of_date": date(2025, 2, 28),
                "signal_snapshot_summary": {
                    "macro_regime": "US Mid Expansion (rec_12m=16%, mom=+0.18)",
                    "credit_regime": "TIGHT (HY OAS 295 bps, z=-0.65)",
                    "top_views": ["SPY +65 bps", "QQQ +95 bps", "GLD +30 bps"],
                },
                "policy_saa": {"VTI": 0.30, "QQQ": 0.15, "VXUS": 0.15, "IEF": 0.15, "SHV": 0.15, "GLD": 0.10},
                "pure_system": {"VTI": 0.28, "QQQ": 0.22, "VXUS": 0.12, "IEF": 0.13, "SHV": 0.13, "GLD": 0.12},
                "approved": {"VTI": 0.28, "QQQ": 0.22, "VXUS": 0.12, "IEF": 0.13, "SHV": 0.13, "GLD": 0.12},
                "override_thesis": "",
            },
            {
                "decision_date": date(2025, 6, 2),
                "solver_method": "bl_mvo",
                "portfolio_value_usd": 3_340_000.0,
                "slippage_bps": 10.0,
                "signal_as_of_date": date(2025, 5, 30),
                "signal_snapshot_summary": {
                    "macro_regime": "US Late Upswing (rec_12m=24%, mom=+0.08)",
                    "credit_regime": "NEUTRAL (HY OAS 325 bps, z=+0.15)",
                    "top_views": ["QQQ +45 bps", "GLD +75 bps", "IEF +40 bps"],
                },
                "policy_saa": {"VTI": 0.30, "QQQ": 0.15, "VXUS": 0.15, "IEF": 0.15, "SHV": 0.15, "GLD": 0.10},
                "pure_system": {"VTI": 0.26, "QQQ": 0.19, "VXUS": 0.14, "IEF": 0.15, "SHV": 0.13, "GLD": 0.13},
                "approved": {"VTI": 0.22, "QQQ": 0.13, "VXUS": 0.14, "IEF": 0.18, "SHV": 0.20, "GLD": 0.13},
                "override_thesis": "Trimmed QQQ and VTI ahead of quarterly RSU vest to fund Q3 home down-payment reserve.",
            },
            {
                "decision_date": date(2025, 9, 2),
                "solver_method": "bl_mvo",
                "portfolio_value_usd": 3_460_000.0,
                "slippage_bps": 10.0,
                "signal_as_of_date": date(2025, 8, 29),
                "signal_snapshot_summary": {
                    "macro_regime": "US Mid Expansion / Resilient AI Capex (rec_12m=18%)",
                    "credit_regime": "NEUTRAL (HY OAS 318 bps, z=+0.05)",
                    "top_views": ["QQQ +80 bps", "GLD +65 bps", "VXUS +35 bps"],
                },
                "policy_saa": {"VTI": 0.30, "QQQ": 0.15, "VXUS": 0.15, "IEF": 0.15, "SHV": 0.15, "GLD": 0.10},
                "pure_system": {"VTI": 0.27, "QQQ": 0.21, "VXUS": 0.15, "IEF": 0.12, "SHV": 0.11, "GLD": 0.14},
                "approved": {"VTI": 0.27, "QQQ": 0.21, "VXUS": 0.15, "IEF": 0.12, "SHV": 0.11, "GLD": 0.14},
                "override_thesis": "",
            },
            {
                "decision_date": date(2025, 12, 1),
                "solver_method": "bl_mvo",
                "portfolio_value_usd": 3_620_000.0,
                "slippage_bps": 10.0,
                "signal_as_of_date": date(2025, 11, 28),
                "signal_snapshot_summary": {
                    "macro_regime": "US Late Upswing / Peak (rec_12m=14%, G20 Slowdown)",
                    "credit_regime": "WIDENING (HY OAS 348 bps, z=+1.36)",
                    "top_views": ["IEF vs HYG +87 bps", "GLD +70 bps", "QQQ -55 bps"],
                },
                "policy_saa": {"VTI": 0.30, "QQQ": 0.15, "VXUS": 0.15, "IEF": 0.15, "SHV": 0.15, "GLD": 0.10},
                "pure_system": {"VTI": 0.25, "QQQ": 0.14, "VXUS": 0.14, "IEF": 0.18, "SHV": 0.14, "GLD": 0.15},
                "approved": {"VTI": 0.24, "QQQ": 0.17, "VXUS": 0.12, "IEF": 0.16, "SHV": 0.13, "GLD": 0.18},
                "override_thesis": "Retained +3% gold hedge and +3% QQQ secular AI exposure after tax-loss harvesting review.",
            },
        ],
        "Devon Brooks": [
            {
                "decision_date": date(2025, 3, 3),
                "solver_method": "bl_mvo",
                "portfolio_value_usd": 4_500_000.0,
                "slippage_bps": 15.0,
                "signal_as_of_date": date(2025, 2, 28),
                "signal_snapshot_summary": {
                    "macro_regime": "Global Divergent Expansion (USA +0.18, IND +0.24, DEU -0.10)",
                    "credit_regime": "TIGHT (HY OAS 295 bps, z=-0.65)",
                    "top_views": ["INDA +120 bps", "SPY +70 bps", "HYG +45 bps", "GLD +60 bps"],
                },
                "policy_saa": {"SPY": 0.24, "QQQ": 0.14, "INDA": 0.12, "EWG": 0.10, "HYG": 0.12, "IEF": 0.10, "GLD": 0.10, "SHV": 0.08},
                "pure_system": {"SPY": 0.26, "QQQ": 0.16, "INDA": 0.16, "EWG": 0.06, "HYG": 0.12, "IEF": 0.08, "GLD": 0.11, "SHV": 0.05},
                "approved": {"SPY": 0.22, "QQQ": 0.14, "INDA": 0.18, "EWG": 0.10, "HYG": 0.06, "IEF": 0.08, "GLD": 0.17, "SHV": 0.05},
                "override_thesis": "Cut HYG credit beta in half and added +6% GLD / +4% EWG on European fiscal impulse catalyst.",
            },
            {
                "decision_date": date(2025, 6, 2),
                "solver_method": "bl_mvo",
                "portfolio_value_usd": 4_720_000.0,
                "slippage_bps": 15.0,
                "signal_as_of_date": date(2025, 5, 30),
                "signal_snapshot_summary": {
                    "macro_regime": "Europe Upswing / US Late Cycle (DEU +0.32, JPN +0.05)",
                    "credit_regime": "NEUTRAL (HY OAS 325 bps, z=+0.15)",
                    "top_views": ["EWG +95 bps", "GLD +85 bps", "INDA +60 bps"],
                },
                "policy_saa": {"SPY": 0.24, "QQQ": 0.14, "INDA": 0.12, "EWG": 0.10, "HYG": 0.12, "IEF": 0.10, "GLD": 0.10, "SHV": 0.08},
                "pure_system": {"SPY": 0.22, "QQQ": 0.14, "INDA": 0.14, "EWG": 0.14, "HYG": 0.09, "IEF": 0.09, "GLD": 0.13, "SHV": 0.05},
                "approved": {"SPY": 0.22, "QQQ": 0.14, "INDA": 0.14, "EWG": 0.14, "HYG": 0.09, "IEF": 0.09, "GLD": 0.13, "SHV": 0.05},
                "override_thesis": "",
            },
            {
                "decision_date": date(2025, 9, 2),
                "solver_method": "bl_mvo",
                "portfolio_value_usd": 4_950_000.0,
                "slippage_bps": 15.0,
                "signal_as_of_date": date(2025, 8, 29),
                "signal_snapshot_summary": {
                    "macro_regime": "Global Sync Slowing (G20 rec_12m=31%, USA Late Cycle)",
                    "credit_regime": "WIDENING (HY OAS 342 bps, z=+0.92)",
                    "top_views": ["IEF vs HYG +80 bps", "GLD +110 bps", "QQQ +40 bps"],
                },
                "policy_saa": {"SPY": 0.24, "QQQ": 0.14, "INDA": 0.12, "EWG": 0.10, "HYG": 0.12, "IEF": 0.10, "GLD": 0.10, "SHV": 0.08},
                "pure_system": {"SPY": 0.20, "QQQ": 0.15, "INDA": 0.12, "EWG": 0.12, "HYG": 0.05, "IEF": 0.14, "GLD": 0.17, "SHV": 0.05},
                "approved": {"SPY": 0.18, "QQQ": 0.18, "INDA": 0.11, "EWG": 0.10, "HYG": 0.02, "IEF": 0.15, "GLD": 0.21, "SHV": 0.05},
                "override_thesis": "Pressed real-asset gold overweight (+4%) and near-zero HYG ahead of Q4 credit widening.",
            },
            {
                "decision_date": date(2025, 12, 1),
                "solver_method": "bl_mvo",
                "portfolio_value_usd": 5_180_000.0,
                "slippage_bps": 15.0,
                "signal_as_of_date": date(2025, 11, 28),
                "signal_snapshot_summary": {
                    "macro_regime": "G20 Accelerating Contraction / USA Late Peak",
                    "credit_regime": "WIDENING (HY OAS 348 bps, z=+1.36)",
                    "top_views": ["IEF vs HYG +87 bps", "GLD +90 bps", "EWG -2 bps"],
                },
                "policy_saa": {"SPY": 0.24, "QQQ": 0.14, "INDA": 0.12, "EWG": 0.10, "HYG": 0.12, "IEF": 0.10, "GLD": 0.10, "SHV": 0.08},
                "pure_system": {"SPY": 0.20, "QQQ": 0.13, "INDA": 0.12, "EWG": 0.12, "HYG": 0.04, "IEF": 0.16, "GLD": 0.18, "SHV": 0.05},
                "approved": {"SPY": 0.20, "QQQ": 0.13, "INDA": 0.12, "EWG": 0.12, "HYG": 0.04, "IEF": 0.16, "GLD": 0.18, "SHV": 0.05},
                "override_thesis": "",
            },
        ],
        "Robert & Elena Vance": [
            {
                "decision_date": date(2025, 3, 3),
                "solver_method": "risk_parity",
                "portfolio_value_usd": 1_850_000.0,
                "slippage_bps": 8.0,
                "signal_as_of_date": date(2025, 2, 28),
                "signal_snapshot_summary": {
                    "macro_regime": "US Expansion / Balanced Rate Vol",
                    "credit_regime": "TIGHT (HY OAS 295 bps, WATCH veto active)",
                    "top_views": ["Risk Parity ERC balance across Equities, Rates, TIPS, and Gold"],
                },
                "policy_saa": {"VTI": 0.24, "VEA": 0.10, "IEF": 0.22, "TIP": 0.12, "SHV": 0.22, "GLD": 0.10},
                "pure_system": {"VTI": 0.16, "VEA": 0.09, "IEF": 0.25, "TIP": 0.18, "SHV": 0.20, "GLD": 0.12},
                "approved": {"VTI": 0.16, "VEA": 0.09, "IEF": 0.25, "TIP": 0.18, "SHV": 0.20, "GLD": 0.12},
                "override_thesis": "",
            },
            {
                "decision_date": date(2025, 6, 2),
                "solver_method": "risk_parity",
                "portfolio_value_usd": 1_890_000.0,
                "slippage_bps": 8.0,
                "signal_as_of_date": date(2025, 5, 30),
                "signal_snapshot_summary": {
                    "macro_regime": "US Late Cycle (Inflation Z elevated)",
                    "credit_regime": "NEUTRAL (HY OAS 325 bps)",
                    "top_views": ["Higher TIPS + SHV risk budget for sequence-of-returns protection"],
                },
                "policy_saa": {"VTI": 0.24, "VEA": 0.10, "IEF": 0.22, "TIP": 0.12, "SHV": 0.22, "GLD": 0.10},
                "pure_system": {"VTI": 0.15, "VEA": 0.09, "IEF": 0.24, "TIP": 0.19, "SHV": 0.21, "GLD": 0.12},
                "approved": {"VTI": 0.11, "VEA": 0.07, "IEF": 0.22, "TIP": 0.20, "SHV": 0.28, "GLD": 0.12},
                "override_thesis": "Raised T-bill cash ladder to 28% ahead of upcoming mortgage payoff milestone.",
            },
            {
                "decision_date": date(2025, 9, 2),
                "solver_method": "risk_parity",
                "portfolio_value_usd": 1_925_000.0,
                "slippage_bps": 8.0,
                "signal_as_of_date": date(2025, 8, 29),
                "signal_snapshot_summary": {
                    "macro_regime": "Slowing Global Growth / Stable Treasuries",
                    "credit_regime": "WIDENING (HY OAS 342 bps)",
                    "top_views": ["Defensive ERC tilt toward IEF, TIP, and Gold"],
                },
                "policy_saa": {"VTI": 0.24, "VEA": 0.10, "IEF": 0.22, "TIP": 0.12, "SHV": 0.22, "GLD": 0.10},
                "pure_system": {"VTI": 0.14, "VEA": 0.08, "IEF": 0.25, "TIP": 0.19, "SHV": 0.21, "GLD": 0.13},
                "approved": {"VTI": 0.14, "VEA": 0.08, "IEF": 0.25, "TIP": 0.19, "SHV": 0.21, "GLD": 0.13},
                "override_thesis": "",
            },
            {
                "decision_date": date(2025, 12, 1),
                "solver_method": "risk_parity",
                "portfolio_value_usd": 1_960_000.0,
                "slippage_bps": 8.0,
                "signal_as_of_date": date(2025, 11, 28),
                "signal_snapshot_summary": {
                    "macro_regime": "Late Upswing / Peak + WIDENING spreads",
                    "credit_regime": "WIDENING (HY OAS 348 bps, z=+1.36)",
                    "top_views": ["Maintain defensive ERC balance with 14% GLD inflation hedge"],
                },
                "policy_saa": {"VTI": 0.24, "VEA": 0.10, "IEF": 0.22, "TIP": 0.12, "SHV": 0.22, "GLD": 0.10},
                "pure_system": {"VTI": 0.14, "VEA": 0.08, "IEF": 0.24, "TIP": 0.19, "SHV": 0.21, "GLD": 0.14},
                "approved": {"VTI": 0.14, "VEA": 0.08, "IEF": 0.24, "TIP": 0.19, "SHV": 0.21, "GLD": 0.14},
                "override_thesis": "",
            },
        ],
    }


def seed_demo_decision_histories(
    session: Session,
    price_fetcher: PriceFetcher | None = None,
) -> dict[str, int]:
    """Idempotently seed 4 quarterly 2025-2026 decisions + Shadow NAV for 3 showcase personas."""
    schedules = _build_showcase_schedules()
    fetcher = price_fetcher or (lambda tkrs, yrs: fetch_price_history_raw(tkrs, max_years=yrs))

    seeded_clients = 0
    skipped_clients = 0

    # Collect union of tickers only for clients that actually need seeding so we fetch prices once.
    pending_clients: list[tuple[Client, int, list[dict[str, Any]]]] = []
    all_needed_tickers: set[str] = {BENCHMARK_TICKER}

    for client_name, checkpoints in schedules.items():
        client = session.scalar(select(Client).where(Client.name == client_name))
        if client is None:
            continue
        existing = list_decisions_for_client(session, client.id)
        if existing:
            skipped_clients += 1
            continue
        versions = list_ips_versions(session, client.id)
        if not versions:
            continue
        pending_clients.append((client, versions[0].id, checkpoints))
        for cp in checkpoints:
            all_needed_tickers.update(cp["policy_saa"].keys())
            all_needed_tickers.update(cp["pure_system"].keys())
            all_needed_tickers.update(cp["approved"].keys())

    if not pending_clients:
        return {"seeded": 0, "skipped": skipped_clients}

    prices_df = fetcher(tuple(sorted(all_needed_tickers)), 3)
    spy_series = prices_df[BENCHMARK_TICKER] if BENCHMARK_TICKER in prices_df.columns else prices_df.iloc[:, 0]

    for client, ips_ver_id, checkpoints in pending_clients:
        prior_w: dict[str, float] | None = None
        last_slip = 10.0
        for cp in checkpoints:
            override_l1 = compute_override_l1_delta(cp["pure_system"], cp["approved"])
            override_flag = override_l1 > OVERRIDE_THRESHOLD_L1
            last_slip = float(cp.get("slippage_bps", 10.0))
            base_prev = prior_w if prior_w is not None else cp["policy_saa"]
            latest_px = _latest_prices_map(prices_df, cp["decision_date"])
            trades = generate_paper_trades(
                prior_weights=base_prev,
                approved_weights=cp["approved"],
                portfolio_value_usd=cp["portfolio_value_usd"],
                slippage_bps=last_slip,
                no_trade_buffer_pct=0.5,
                latest_prices=latest_px,
                trade_date=cp["decision_date"],
            )
            est_fric = round(sum(tr.est_slippage_bps for tr in trades), 4)
            create_decision_with_trades(
                session=session,
                client_id=client.id,
                ips_version_id=ips_ver_id,
                decision_date=cp["decision_date"],
                solver_method=cp["solver_method"],
                signal_as_of_date=cp["signal_as_of_date"],
                signal_snapshot_json=cp["signal_snapshot_summary"],
                policy_saa_weights=cp["policy_saa"],
                system_optimal_weights=cp["pure_system"],
                approved_weights=cp["approved"],
                override_flag=override_flag,
                override_l1_delta=override_l1,
                override_thesis=cp["override_thesis"],
                est_friction_bps=est_fric,
                portfolio_value_usd=cp["portfolio_value_usd"],
                trades=[tr.model_dump() for tr in trades],
            )
            prior_w = cp["approved"]

        all_decs = list_decisions_for_client(session, client.id)
        nav_df, _ = simulate_three_curve_shadow_nav(
            decisions=all_decs,
            price_history_df=prices_df,
            spy_series=spy_series,
            initial_nav=100.0,
            slippage_bps=last_slip,
        )
        if not nav_df.empty:
            upsert_shadow_nav_series(session, client.id, nav_df.to_dict(orient="records"))
        seeded_clients += 1

    return {"seeded": seeded_clients, "skipped": skipped_clients}
