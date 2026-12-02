"""Idempotent PostgreSQL seed script populating 3 institutional WealthTech client personas."""

from __future__ import annotations

from datetime import date, timedelta
import sys
from pathlib import Path

from sqlalchemy import select

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from core.ips.compiler import compile_ips_to_constraints
from core.ips.intake import LiquidityMilestone, RRTTLLUProfile
from core.ips.rebalancer import compute_drift_and_rebalance
from db.models import Client
from db.repository import (
    create_client,
    create_ips_version,
    record_rebalance_event,
    save_portfolio_snapshot,
)
from db.session import get_session


def _build_seed_personas() -> list[dict]:
    """Define three realistic client personas with initial IPS versions and drifted snapshots."""
    # Persona 1: Tech Executive with concentrated RSUs (seeded with v1 -> v2 history for diffing)
    tech_exec_v1 = RRTTLLUProfile(
        target_annual_return=0.095,
        income_need_annual=0.0,
        inflation_assumption=0.025,
        objective_mode="Max Sharpe",
        risk_ability="High",
        risk_willingness="Moderate",
        max_acceptable_drawdown=0.22,
        horizon_years=18,
        investment_stage="Accumulation",
        milestones=[
            LiquidityMilestone(year=3, amount=350_000.0, label="Primary Residence Down Payment"),
            LiquidityMilestone(year=10, amount=240_000.0, label="Children's College Tuition"),
        ],
        tax_bracket=0.37,
        account_type="Taxable",
        prefer_tax_efficiency=True,
        portfolio_value=3_200_000.0,
        annual_contribution=180_000.0,
        annual_withdrawal=0.0,
        near_term_cash_need_12m=220_000.0,
        emergency_reserve_pct=0.05,
        jurisdiction="US — Individual Prudent Investor (Rule 10b5-1 Overlay)",
        single_issuer_cap=0.30,
        investment_universe=["VTI", "VXUS", "BND", "SGOV", "GLD", "AAPL", "MSFT", "NVDA"],
        excluded_tickers=[],
        concentrated_holding_ticker="NVDA",
        concentrated_holding_max_pct=0.25,
        rebalance_band_pct=0.05,
        target_terminal_wealth=15_000_000.0,
        risk_free_rate=0.0425,
        lookback_years=5,
        unique_notes="Senior AI engineering VP with quarterly RSU vesting; initial policy draft prior to 10b5-1 diversification cap.",
    )
    tech_exec_v2 = tech_exec_v1.model_copy(
        update={
            "target_annual_return": 0.085,
            "concentrated_holding_max_pct": 0.15,
            "near_term_cash_need_12m": 280_000.0,
            "rebalance_band_pct": 0.06,
            "unique_notes": (
                "Tightened NVDA employer-stock cap from 25% to 15% under staged 10b5-1 plan; "
                "widened taxable rebalance corridors to +/-6% to curb short-term capital gains."
            ),
        }
    )

    # Persona 2: Near-Retiree Household with staggered liquidity milestones
    near_retiree_v1 = RRTTLLUProfile(
        target_annual_return=0.062,
        income_need_annual=72_000.0,
        inflation_assumption=0.025,
        objective_mode="Max Sharpe",
        risk_ability="Moderate",
        risk_willingness="Low",
        max_acceptable_drawdown=0.14,
        horizon_years=15,
        investment_stage="Transition",
        milestones=[
            LiquidityMilestone(year=2, amount=120_000.0, label="Mortgage Payoff at Retirement"),
            LiquidityMilestone(year=5, amount=90_000.0, label="Healthcare & Travel Bridge Reserve"),
        ],
        tax_bracket=0.24,
        account_type="Tax-Deferred",
        prefer_tax_efficiency=True,
        portfolio_value=1_850_000.0,
        annual_contribution=25_000.0,
        annual_withdrawal=72_000.0,
        near_term_cash_need_12m=140_000.0,
        emergency_reserve_pct=0.08,
        jurisdiction="US — Individual IRA / Joint Retirement Mandate",
        single_issuer_cap=0.35,
        investment_universe=["VTI", "VXUS", "BND", "SGOV", "TLT", "GLD"],
        excluded_tickers=[],
        rebalance_band_pct=0.04,
        target_terminal_wealth=1_200_000.0,
        risk_free_rate=0.0425,
        lookback_years=5,
        unique_notes="Retiring in 24 months; sequence-of-returns protection and liquidity ladder are top fiduciary priorities.",
    )

    # Persona 3: Conservative Endowment / Foundation (UPMIFA, Tax-Exempt, ESG exclusion)
    endowment_v1 = RRTTLLUProfile(
        target_annual_return=0.065,
        income_need_annual=562_500.0,
        inflation_assumption=0.025,
        objective_mode="Min Variance",
        risk_ability="Moderate",
        risk_willingness="Low",
        max_acceptable_drawdown=0.12,
        horizon_years=30,
        investment_stage="Perpetual",
        milestones=[
            LiquidityMilestone(year=4, amount=600_000.0, label="STEM Lab Capital Grant"),
        ],
        tax_bracket=0.0,
        account_type="Tax-Exempt",
        prefer_tax_efficiency=False,
        portfolio_value=12_500_000.0,
        annual_contribution=200_000.0,
        annual_withdrawal=562_500.0,
        near_term_cash_need_12m=625_000.0,
        emergency_reserve_pct=0.05,
        jurisdiction="US — UPMIFA 501(c)(3) Foundation Board Mandate",
        single_issuer_cap=0.35,
        investment_universe=["VTI", "VXUS", "BND", "SGOV", "TLT", "GLD", "XOM"],
        excluded_tickers=["XOM"],
        rebalance_band_pct=0.05,
        target_terminal_wealth=12_500_000.0,
        risk_free_rate=0.0425,
        lookback_years=7,
        unique_notes="4.5% annual grant-making spend policy under UPMIFA; fossil-fuel producers (XOM) excluded per board ESG charter.",
    )

    return [
        {
            "name": "Maya Chen",
            "persona_tag": "Tech Exec • Concentrated RSUs",
            "versions": [
                (
                    tech_exec_v1,
                    {
                        "VTI": 0.22,
                        "VXUS": 0.10,
                        "BND": 0.12,
                        "SGOV": 0.14,
                        "GLD": 0.08,
                        "AAPL": 0.08,
                        "MSFT": 0.08,
                        "NVDA": 0.18,
                    },
                ),
                (
                    tech_exec_v2,
                    {
                        "VTI": 0.25,
                        "VXUS": 0.12,
                        "BND": 0.13,
                        "SGOV": 0.16,
                        "GLD": 0.09,
                        "AAPL": 0.05,
                        "MSFT": 0.07,
                        "NVDA": 0.13,
                    },
                ),
            ],
            "snapshot_holdings": {
                "VTI": 620_000.0,
                "VXUS": 260_000.0,
                "BND": 310_000.0,
                "SGOV": 290_000.0,
                "GLD": 240_000.0,
                "AAPL": 210_000.0,
                "MSFT": 250_000.0,
                # NVDA rallied / vested to ~31.9% — deliberately breaches the 13% +/- 6% corridor!
                "NVDA": 1_020_000.0,
            },
        },
        {
            "name": "Robert & Elena Vance",
            "persona_tag": "Near-Retiree • Liquidity Milestones",
            "versions": [
                (
                    near_retiree_v1,
                    {
                        "VTI": 0.24,
                        "VXUS": 0.10,
                        "BND": 0.24,
                        "SGOV": 0.22,
                        "TLT": 0.10,
                        "GLD": 0.10,
                    },
                ),
            ],
            "snapshot_holdings": {
                # Equities drifted up to ~32.4% while SGOV liquidity reserve dropped below target.
                "VTI": 600_000.0,
                "VXUS": 215_000.0,
                "BND": 395_000.0,
                "SGOV": 285_000.0,
                "TLT": 165_000.0,
                "GLD": 190_000.0,
            },
        },
        {
            "name": "Pacific Coast STEM Foundation",
            "persona_tag": "Conservative Endowment • UPMIFA",
            "versions": [
                (
                    endowment_v1,
                    {
                        "VTI": 0.22,
                        "VXUS": 0.12,
                        "BND": 0.26,
                        "SGOV": 0.18,
                        "TLT": 0.12,
                        "GLD": 0.10,
                    },
                ),
            ],
            "snapshot_holdings": {
                "VTI": 3_450_000.0,
                "VXUS": 1_400_000.0,
                "BND": 2_950_000.0,
                "SGOV": 2_100_000.0,
                "TLT": 1_300_000.0,
                "GLD": 1_300_000.0,
            },
        },
    ]


def seed_database(database_url: str | None = None) -> dict[str, int]:
    """Idempotently seed the 3 institutional client personas, IPS versions, snapshots, and events."""
    created_clients = 0
    skipped_clients = 0

    with get_session(database_url) as session:
        for persona in _build_seed_personas():
            existing = session.scalar(select(Client).where(Client.name == persona["name"]))
            if existing is not None:
                skipped_clients += 1
                continue

            latest_profile = persona["versions"][-1][0]
            client = create_client(
                session=session,
                name=persona["name"],
                persona_tag=persona["persona_tag"],
                tax_bracket=latest_profile.tax_bracket,
                horizon_years=latest_profile.horizon_years,
            )

            latest_version = None
            latest_weights: dict[str, float] = {}
            for profile, target_weights in persona["versions"]:
                spec, conflicts = compile_ips_to_constraints(profile)
                latest_version = create_ips_version(
                    session=session,
                    client_id=client.id,
                    profile=profile,
                    spec=spec,
                    conflicts=conflicts,
                    target_weights=target_weights,
                    status="active",
                )
                latest_weights = target_weights

            snap = save_portfolio_snapshot(
                session=session,
                client_id=client.id,
                as_of_date=date.today() - timedelta(days=1),
                holdings=persona["snapshot_holdings"],
            )

            if latest_version is not None:
                latest_spec, _ = compile_ips_to_constraints(latest_profile)
                plan = compute_drift_and_rebalance(
                    holdings_values=persona["snapshot_holdings"],
                    target_weights=latest_weights,
                    rebalance_band_pct=latest_profile.rebalance_band_pct,
                    constraint_spec=latest_spec,
                    tax_bracket=latest_profile.tax_bracket,
                )
                record_rebalance_event(
                    session=session,
                    client_id=client.id,
                    ips_version_id=latest_version.id,
                    snapshot_id=snap.id,
                    plan=plan,
                )

            created_clients += 1

    return {"created": created_clients, "skipped": skipped_clients}


if __name__ == "__main__":
    summary = seed_database()
    print(f"Seed complete: created={summary['created']}, skipped={summary['skipped']}")
