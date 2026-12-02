"""Unit tests for RRTTLLU IPS Compiler, Conflict Detector, Goal MC, and Governance PDF."""

from __future__ import annotations

import pytest

from core.ips.compiler import compile_ips_to_constraints, governing_risk_tier
from core.ips.goals import run_goal_funding_monte_carlo
from core.ips.intake import LiquidityMilestone, RRTTLLUProfile, diff_rrttllu_profiles
from core.ips.pdf_export import generate_ips_pdf


def test_governing_risk_tier_takes_more_conservative_side() -> None:
    p1 = RRTTLLUProfile(risk_ability="High", risk_willingness="Low")
    p2 = RRTTLLUProfile(risk_ability="Low", risk_willingness="High")
    p3 = RRTTLLUProfile(risk_ability="Moderate", risk_willingness="Moderate")

    assert governing_risk_tier(p1) == "Low"
    assert governing_risk_tier(p2) == "Low"
    assert governing_risk_tier(p3) == "Moderate"


def test_compiler_translates_rrttllu_to_valid_constraint_spec() -> None:
    profile = RRTTLLUProfile(
        target_annual_return=0.08,
        risk_ability="High",
        risk_willingness="Moderate",
        max_acceptable_drawdown=0.20,
        horizon_years=15,
        portfolio_value=2_000_000.0,
        near_term_cash_need_12m=200_000.0,
        emergency_reserve_pct=0.05,
        single_issuer_cap=0.35,
        investment_universe=["VTI", "VXUS", "BND", "SGOV", "NVDA", "XOM"],
        excluded_tickers=["XOM"],
        concentrated_holding_ticker="NVDA",
        concentrated_holding_max_pct=0.15,
        rebalance_band_pct=0.06,
    )

    spec, conflicts = compile_ips_to_constraints(profile)

    assert spec.max_volatility is not None and spec.max_volatility <= 0.16
    assert spec.max_cvar_95 is not None and 0.015 <= spec.max_cvar_95 <= 0.034
    # 10% near-term cash + 5% emergency reserve = 15% liquidity floor
    assert abs(spec.min_liquidity_pct - 0.15) < 1e-6
    assert spec.excluded_tickers == ["XOM"]
    assert spec.max_weights["NVDA"] == pytest.approx(0.15)
    assert spec.rebalance_band_pct == pytest.approx(0.06)
    assert "XOM" not in spec.effective_tickers()

    # Ability (High) vs Willingness (Moderate) conflict must be flagged
    codes = {c.code for c in conflicts}
    assert "RISK_ABILITY_WILLINGNESS_GAP" in codes


def test_conflict_detector_flags_return_exceeding_risk_capacity_and_short_horizon() -> None:
    profile = RRTTLLUProfile(
        target_annual_return=0.12,
        risk_ability="Low",
        risk_willingness="Low",
        horizon_years=3,
        portfolio_value=500_000.0,
        near_term_cash_need_12m=100_000.0,
        tax_bracket=0.37,
        account_type="Taxable",
        rebalance_band_pct=0.02,
    )

    _, conflicts = compile_ips_to_constraints(profile)
    codes = {c.code for c in conflicts}

    assert "RETURN_EXCEEDS_RISK_CAPACITY" in codes
    assert "SHORT_HORIZON_AGGRESSIVE_MANDATE" in codes
    assert "LIQUIDITY_DRAIN_VS_GROWTH" in codes
    assert "TAX_DRAG_TIGHT_BANDS" in codes


def test_version_diff_identifies_changed_fields() -> None:
    v1 = RRTTLLUProfile(target_annual_return=0.09, concentrated_holding_max_pct=0.25)
    v2 = v1.model_copy(update={"target_annual_return": 0.08, "concentrated_holding_max_pct": 0.15})

    diffs = diff_rrttllu_profiles(v1.model_dump(mode="json"), v2.model_dump(mode="json"))
    changed_fields = {d["Field"] for d in diffs}
    assert "Target Annual Return" in changed_fields
    assert "Concentrated Holding Max Pct" in changed_fields
    assert len(diffs) == 2


def test_goal_funding_monte_carlo_probabilities_and_levers() -> None:
    sim = run_goal_funding_monte_carlo(
        initial_wealth=1_000_000.0,
        expected_return=0.075,
        volatility=0.14,
        horizon_years=15,
        annual_contribution=40_000.0,
        annual_withdrawal=20_000.0,
        inflation_rate=0.025,
        milestones=[LiquidityMilestone(year=4, amount=150_000.0, label="Home Purchase")],
        target_terminal_wealth=1_500_000.0,
        n_paths=1200,
        seed=42,
    )

    assert 0.0 <= sim.success_probability <= 1.0
    assert abs((sim.success_probability + sim.shortfall_probability) - 1.0) < 1e-9
    assert sim.p10_terminal_wealth <= sim.median_terminal_wealth <= sim.p90_terminal_wealth
    assert len(sim.sensitivity_levers) == 4
    # Increasing savings should never lower probability of goal success
    savings_lever = next(lv for lv in sim.sensitivity_levers if "Savings" in lv.lever_name)
    assert savings_lever.new_success_probability >= sim.success_probability - 0.02


def test_governance_pdf_export_returns_valid_pdf_bytes() -> None:
    profile = RRTTLLUProfile(
        concentrated_holding_ticker="NVDA",
        concentrated_holding_max_pct=0.15,
        unique_notes="10b5-1 diversification schedule — Q1 review.",
    )
    spec, conflicts = compile_ips_to_constraints(profile)
    allocs = [
        {"ticker": "VTI", "target_weight": 0.40, "min_band": 0.35, "max_band": 0.45},
        {"ticker": "BND", "target_weight": 0.35, "min_band": 0.30, "max_band": 0.40},
        {"ticker": "SGOV", "target_weight": 0.25, "min_band": 0.20, "max_band": 0.30},
    ]

    pdf_bytes = generate_ips_pdf(
        client_name="Maya Chen",
        persona_tag="Tech Exec • Concentrated RSUs",
        version_num=2,
        status="active",
        profile=profile,
        spec=spec,
        conflicts=conflicts,
        target_allocations=allocs,
        goal_success_pct=0.84,
    )

    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1500
