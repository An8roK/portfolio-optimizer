"""RRTTLLU Investment Policy Statement intake models, policy conflict detector, and diffing."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator

from core.engine.contracts import ConstraintSpec, OptimizationObjective

RiskLevel = Literal["Low", "Moderate", "High"]
AccountType = Literal["Taxable", "Tax-Deferred", "Tax-Exempt"]
InvestmentStage = Literal["Accumulation", "Transition", "Distribution", "Perpetual"]
ConflictSeverity = Literal["HIGH", "MEDIUM", "INFO"]
HorizonType = Literal["FINITE", "PERPETUAL"]
CreditVetoTier = Literal["NONE", "DISTRESSED", "ELEVATED", "WATCH"]
RebalanceCadence = Literal["Monthly", "Quarterly", "Threshold-Only"]

ALL_ASSET_CLASSES: tuple[str, ...] = (
    "Equities",
    "Sovereign Bonds",
    "Credit",
    "Real Assets",
    "Cash",
)
ALL_MARKETS: tuple[str, ...] = ("US", "India", "Dev Ex-US", "EM")

RISK_ORDER: dict[RiskLevel, int] = {"Low": 0, "Moderate": 1, "High": 2}
# Realistic long-term gross annualized return capacities by governing risk tier.
TIER_RETURN_CAPACITY: dict[RiskLevel, float] = {
    "Low": 0.055,
    "Moderate": 0.085,
    "High": 0.125,
}


class LiquidityMilestone(BaseModel):
    """Discrete future cash-flow event (e.g., tuition, home purchase, grant distribution)."""

    year: int = Field(ge=1, le=50)
    amount: float = Field(gt=0.0)
    label: str = Field(min_length=1, max_length=120)


class RRTTLLUProfile(BaseModel):
    """Institutional RRTTLLU Investment Policy Statement (IPS) intake schema."""

    # R — Return Objectives
    target_annual_return: float = Field(default=0.075, ge=0.0, le=0.35)
    income_need_annual: float = Field(default=0.0, ge=0.0)
    inflation_assumption: float = Field(default=0.025, ge=0.0, le=0.12)
    objective_mode: OptimizationObjective = Field(default="Max Sharpe")

    # R — Risk Tolerance (Ability vs. Willingness)
    risk_ability: RiskLevel = Field(default="Moderate")
    risk_willingness: RiskLevel = Field(default="Moderate")
    max_acceptable_drawdown: float = Field(default=0.20, ge=0.05, le=0.60)
    max_volatility_override: float | None = Field(default=None, gt=0.02, le=0.60)

    # T — Time Horizon
    horizon_years: int = Field(default=15, ge=1, le=50)
    investment_stage: InvestmentStage = Field(default="Accumulation")
    milestones: list[LiquidityMilestone] = Field(default_factory=list)

    # T — Tax Situation
    tax_bracket: float = Field(default=0.32, ge=0.0, le=0.55)
    account_type: AccountType = Field(default="Taxable")
    prefer_tax_efficiency: bool = Field(default=True)

    # L — Liquidity Needs
    portfolio_value: float = Field(default=1_000_000.0, gt=0.0)
    annual_contribution: float = Field(default=50_000.0, ge=0.0)
    annual_withdrawal: float = Field(default=0.0, ge=0.0)
    near_term_cash_need_12m: float = Field(default=50_000.0, ge=0.0)
    emergency_reserve_pct: float = Field(default=0.05, ge=0.0, le=0.50)

    # L — Legal & Regulatory
    jurisdiction: str = Field(default="US — Individual Prudent Investor")
    leverage_allowed: bool = Field(default=False)
    shorting_allowed: bool = Field(default=False)
    single_issuer_cap: float = Field(default=0.35, ge=0.10, le=1.0)

    # U — Unique Circumstances
    investment_universe: list[str] = Field(
        default_factory=lambda: ["VTI", "VXUS", "BND", "SGOV", "GLD", "AAPL", "MSFT", "NVDA"]
    )
    excluded_tickers: list[str] = Field(default_factory=list)
    concentrated_holding_ticker: str | None = Field(default=None)
    concentrated_holding_max_pct: float | None = Field(default=None, ge=0.0, le=0.60)
    rebalance_band_pct: float = Field(default=0.05, ge=0.01, le=0.25)
    target_terminal_wealth: float = Field(default=0.0, ge=0.0)
    risk_free_rate: float = Field(default=0.0425, ge=0.0, le=0.15)
    lookback_years: int = Field(default=5, ge=1, le=10)
    unique_notes: str = Field(default="")

    # Phase 1 Hub-and-Spoke Slider-First & Universe Funnel Fields (backward-compatible defaults)
    horizon_type: HorizonType = Field(default="FINITE")
    eligible_asset_classes: list[str] = Field(default_factory=lambda: list(ALL_ASSET_CLASSES))
    eligible_markets: list[str] = Field(default_factory=lambda: list(ALL_MARKETS))
    credit_veto_tier: CreditVetoTier = Field(default="ELEVATED")
    max_satellite_holdings: int = Field(default=10, ge=0, le=20)
    satellite_sleeve_cap_pct: float = Field(default=20.0, ge=0.0, le=40.0)
    min_factor_coverage_pct: float = Field(default=50.0, ge=0.0, le=100.0)
    taa_tilt_budget_pct: float = Field(default=10.0, ge=0.0, le=15.0)
    est_slippage_bps: float = Field(default=10.0, ge=0.0, le=50.0)
    no_trade_buffer_pct: float = Field(default=0.5, ge=0.0, le=3.0)
    rebalance_cadence: RebalanceCadence = Field(default="Quarterly")
    glidepath_enabled: bool = Field(default=True)
    archetype_name: str | None = Field(default=None)
    optimization_method: str = Field(default="bl_mvo")

    @field_validator("investment_universe", "excluded_tickers", mode="before")
    @classmethod
    def _clean_tickers(cls, v: list[str] | None) -> list[str]:
        if not v:
            return []
        return list(dict.fromkeys(str(t).strip().upper() for t in v if str(t).strip()))

    @field_validator("concentrated_holding_ticker", mode="before")
    @classmethod
    def _clean_concentrated(cls, v: str | None) -> str | None:
        if v is None or not str(v).strip():
            return None
        return str(v).strip().upper()


class ConflictFlag(BaseModel):
    """Structured IPS governance conflict or compliance warning."""

    code: str
    severity: ConflictSeverity
    category: str
    title: str
    detail: str
    recommendation: str


def detect_policy_conflicts(
    profile: RRTTLLUProfile,
    compiled_spec: ConstraintSpec | None = None,
    achievable_return: float | None = None,
) -> list[ConflictFlag]:
    """Audit RRTTLLU inputs for fiduciary IPS policy inconsistencies and risk mismatches."""
    flags: list[ConflictFlag] = []

    ability_rank = RISK_ORDER[profile.risk_ability]
    willing_rank = RISK_ORDER[profile.risk_willingness]
    governing_tier: RiskLevel = (
        profile.risk_ability if ability_rank <= willing_rank else profile.risk_willingness
    )

    # 1. Ability vs. Willingness gap (fiduciary IPS standard: conservative side governs).
    if ability_rank != willing_rank:
        severity: ConflictSeverity = "HIGH" if abs(ability_rank - willing_rank) == 2 else "MEDIUM"
        if ability_rank > willing_rank:
            detail = (
                f"Client has {profile.risk_ability} financial ability to take risk but only "
                f"{profile.risk_willingness} psychological willingness. Under fiduciary IPS standards, "
                f"the more conservative tier ({governing_tier}) governs portfolio construction."
            )
            rec = "Educate client on volatility bands or anchor Strategic Asset Allocation to willingness."
        else:
            detail = (
                f"Client expresses {profile.risk_willingness} willingness to take risk, but balance-sheet "
                f"capacity only supports {profile.risk_ability} risk. Over-allocating to equities jeopardizes "
                "near-term solvency."
            )
            rec = f"Cap portfolio risk strictly at {governing_tier} ability until liquidity/horizon improves."
        flags.append(
            ConflictFlag(
                code="RISK_ABILITY_WILLINGNESS_GAP",
                severity=severity,
                category="Ability vs. Willingness",
                title="Risk Ability vs. Willingness Mismatch",
                detail=detail,
                recommendation=rec,
            )
        )

    # 2. Required return exceeds risk tier capacity or empirical frontier capacity.
    tier_cap = TIER_RETURN_CAPACITY[governing_tier]
    if profile.target_annual_return > tier_cap + 1e-6:
        flags.append(
            ConflictFlag(
                code="RETURN_EXCEEDS_RISK_CAPACITY",
                severity="HIGH",
                category="Return vs. Risk",
                title="Target Return Exceeds Governing Risk Capacity",
                detail=(
                    f"Target annual return ({profile.target_annual_return:.1%}) exceeds the expected "
                    f"long-term capacity (~{tier_cap:.1%}) for a {governing_tier}-risk mandate."
                ),
                recommendation=(
                    "Lower the return objective, increase annual savings, extend the time horizon, "
                    "or document a formal risk-budget increase."
                ),
            )
        )

    if achievable_return is not None and profile.target_annual_return > achievable_return + 1e-4:
        flags.append(
            ConflictFlag(
                code="RETURN_EXCEEDS_FRONTIER",
                severity="HIGH",
                category="Return vs. Risk",
                title="Target Return Exceeds Constrained Frontier Maximum",
                detail=(
                    f"Required return ({profile.target_annual_return:.1%}) is above the maximum "
                    f"achievable return ({achievable_return:.1%}) under compiled IPS bounds."
                ),
                recommendation="Relax weight/volatility caps or revisit the return target.",
            )
        )

    # 3. Short horizon paired with aggressive risk or return expectations.
    if profile.horizon_years <= 5 and (
        governing_tier == "High" or profile.target_annual_return >= 0.085
    ):
        flags.append(
            ConflictFlag(
                code="SHORT_HORIZON_AGGRESSIVE_MANDATE",
                severity="HIGH",
                category="Horizon vs. Risk",
                title="Short Time Horizon Conflicts with Aggressive Objective",
                detail=(
                    f"A {profile.horizon_years}-year horizon leaves minimal recovery time after "
                    "equity drawdowns, conflicting with a high-growth return mandate."
                ),
                recommendation="Increase defensive fixed-income/cash buffer and tighten volatility cap.",
            )
        )

    # 4. High near-term liquidity drain or unsustainable withdrawal rate vs. growth target.
    near_term_ratio = profile.near_term_cash_need_12m / max(profile.portfolio_value, 1.0)
    withdrawal_rate = profile.annual_withdrawal / max(profile.portfolio_value, 1.0)
    if (near_term_ratio >= 0.15 or withdrawal_rate >= 0.05) and profile.target_annual_return >= 0.07:
        flags.append(
            ConflictFlag(
                code="LIQUIDITY_DRAIN_VS_GROWTH",
                severity="MEDIUM",
                category="Liquidity vs. Return",
                title="Liquidity Outflows Constrain Growth Allocation",
                detail=(
                    f"Near-term 12m cash need ({near_term_ratio:.1%}) and/or annual withdrawal rate "
                    f"({withdrawal_rate:.1%}) force a substantial defensive sleeve, creating drag "
                    f"against a {profile.target_annual_return:.1%} return target."
                ),
                recommendation="Segregate a dedicated T-bill/short-bond liquidity bucket and review spending rate.",
            )
        )

    # 5. Concentrated employer stock or single-issuer exposure check.
    if profile.concentrated_holding_ticker:
        ticker = profile.concentrated_holding_ticker
        cap = profile.concentrated_holding_max_pct
        if ticker in set(profile.investment_universe) and ticker not in set(profile.excluded_tickers):
            if cap is None or cap > 0.20:
                flags.append(
                    ConflictFlag(
                        code="CONCENTRATED_SINGLE_STOCK",
                        severity="MEDIUM",
                        category="Concentration",
                        title=f"Concentrated Position Exposure in {ticker}",
                        detail=(
                            f"Client carries concentrated exposure to {ticker} (e.g., employer RSUs), "
                            "which introduces idiosyncratic human-capital and equity correlation risk."
                        ),
                        recommendation=(
                            f"Cap {ticker} at <=15% (or exclude from new purchases) and establish a "
                            "staged 10b5-1 / tax-budgeted diversification schedule."
                        ),
                    )
                )

    # 6. High-tax bracket with tight rebalancing corridors in a taxable account.
    if (
        profile.account_type == "Taxable"
        and profile.tax_bracket >= 0.32
        and profile.rebalance_band_pct <= 0.03
    ):
        flags.append(
            ConflictFlag(
                code="TAX_DRAG_TIGHT_BANDS",
                severity="MEDIUM",
                category="Tax Efficiency",
                title="Tight Rebalancing Corridors May Trigger Excess Capital Gains",
                detail=(
                    f"A ±{profile.rebalance_band_pct:.1%} drift band in a {profile.tax_bracket:.0%} "
                    "taxable bracket increases realized short-term capital gains turnover."
                ),
                recommendation="Widen drift corridors to ±5%–7% and rebalance via cash inflows/dividends first.",
            )
        )

    # 7. Compiled constraint universe check (ensure enough eligible tickers remain).
    if compiled_spec is not None:
        active = compiled_spec.effective_tickers()
        if len(active) < 2:
            flags.append(
                ConflictFlag(
                    code="INSUFFICIENT_ELIGIBLE_UNIVERSE",
                    severity="HIGH",
                    category="Constraint Feasibility",
                    title="Exclusions Leave Fewer Than 2 Eligible Assets",
                    detail=(
                        f"After excluding {', '.join(compiled_spec.excluded_tickers)}, "
                        f"only {len(active)} asset(s) remain in the investment universe."
                    ),
                    recommendation="Add diversified ETFs (e.g., VTI, VXUS, BND, SGOV) to the universe.",
                )
            )
        elif compiled_spec.min_liquidity_pct > 0.0 and not compiled_spec.liquid_mask(active).any():
            flags.append(
                ConflictFlag(
                    code="MISSING_LIQUID_SLEEVE_ASSETS",
                    severity="HIGH",
                    category="Constraint Feasibility",
                    title="No Liquid Sleeve Assets Present for Liquidity Floor",
                    detail=(
                        f"Compiled IPS mandates a {compiled_spec.min_liquidity_pct:.0%} liquidity "
                        "floor, but none of the eligible tickers are liquid/defensive instruments."
                    ),
                    recommendation="Include SHV, SGOV, BND, or TLT in the eligible universe.",
                )
            )

    return flags


def diff_rrttllu_profiles(old_json: dict[str, Any], new_json: dict[str, Any]) -> list[dict[str, str]]:
    """Compute a human-readable field-by-field diff between two IPS versions."""
    keys = sorted(set(old_json.keys()) | set(new_json.keys()))
    changes: list[dict[str, str]] = []
    for key in keys:
        old_val = old_json.get(key)
        new_val = new_json.get(key)
        if old_val != new_val:
            changes.append(
                {
                    "Field": key.replace("_", " ").title(),
                    "Previous": _fmt_diff_val(old_val),
                    "Current": _fmt_diff_val(new_val),
                }
            )
    return changes


def _fmt_diff_val(val: Any) -> str:
    if isinstance(val, float):
        if -1.0 <= val <= 1.0 and val != 0.0:
            return f"{val:.4g}"
        return f"{val:,.2f}"
    if isinstance(val, list):
        return ", ".join(str(x) for x in val) if val else "None"
    return "None" if val is None else str(val)


def create_default_max_universe_profile(
    portfolio_value: float = 1_000_000.0,
    tax_bracket: float = 0.32,
    horizon_years: int = 15,
) -> RRTTLLUProfile:
    """Return a clean starter profile spanning the maximum 220-asset Signal Bus universe.

    Brand-new clients begin completely unfiltered (all 5 asset classes, all 4 markets,
    20 max satellites, credit veto NONE, 0% coverage floor, zero exclusions) so advisors
    can watch the subtractive funnel progressively tighten as controls are adjusted.
    """
    return RRTTLLUProfile(
        target_annual_return=0.08,
        risk_ability="High",
        risk_willingness="Moderate",
        max_acceptable_drawdown=0.22,
        horizon_years=horizon_years,
        horizon_type="FINITE",
        tax_bracket=tax_bracket,
        portfolio_value=portfolio_value,
        annual_contribution=50_000.0,
        annual_withdrawal=0.0,
        near_term_cash_need_12m=25_000.0,
        emergency_reserve_pct=0.05,
        investment_universe=["VTI", "VXUS", "BND", "SGOV", "GLD"],
        excluded_tickers=[],
        eligible_asset_classes=list(ALL_ASSET_CLASSES),
        eligible_markets=list(ALL_MARKETS),
        credit_veto_tier="NONE",
        max_satellite_holdings=20,
        satellite_sleeve_cap_pct=25.0,
        min_factor_coverage_pct=0.0,
        taa_tilt_budget_pct=10.0,
        est_slippage_bps=10.0,
        no_trade_buffer_pct=0.5,
        rebalance_cadence="Quarterly",
        glidepath_enabled=True,
        archetype_name="Custom (Max Universe)",
    )


def compute_risk_glidepath(profile: RRTTLLUProfile) -> pd.DataFrame:
    """Generate the horizon-by-year volatility, equity ceiling, and defensive floor glidepath.

    PERPETUAL mandates (or disabled glidepath) maintain a flat steady-state risk budget;
    FINITE mandates smoothly de-risk toward conservative terminal bounds as remaining years shrink.
    """
    ability_rank = RISK_ORDER[profile.risk_ability]
    willing_rank = RISK_ORDER[profile.risk_willingness]
    gov_tier: RiskLevel = (
        profile.risk_ability if ability_rank <= willing_rank else profile.risk_willingness
    )

    tier_vol_start = {"Low": 0.11, "Moderate": 0.16, "High": 0.22}[gov_tier]
    tier_eq_start = {"Low": 0.40, "Moderate": 0.70, "High": 0.90}[gov_tier]

    dd_vol_cap = max(profile.max_acceptable_drawdown / 2.15, 0.06)
    start_vol = (
        profile.max_volatility_override
        if profile.max_volatility_override is not None
        else min(tier_vol_start, dd_vol_cap)
    )
    if profile.horizon_years <= 3 and profile.horizon_type == "FINITE":
        start_vol = min(start_vol, 0.10)
    elif profile.horizon_years <= 5 and profile.horizon_type == "FINITE":
        start_vol = min(start_vol, 0.13)

    equities_allowed = "Equities" in set(profile.eligible_asset_classes)
    start_eq = tier_eq_start if equities_allowed else 0.0
    if equities_allowed and profile.max_acceptable_drawdown <= 0.12:
        start_eq = min(start_eq, 0.35)

    # Terminal conservative bounds approached at year 0 of a finite horizon.
    end_vol = min(start_vol, 0.075)
    end_eq = min(start_eq, 0.25) if equities_allowed else 0.0
    start_sat = profile.satellite_sleeve_cap_pct if equities_allowed else 0.0
    end_sat = min(start_sat, 5.0) if equities_allowed else 0.0

    span_years = max(int(profile.horizon_years), 1)
    if profile.horizon_type == "PERPETUAL":
        span_years = max(span_years, 25)

    rows: list[dict[str, float | int]] = []
    for yr in range(0, span_years + 1):
        rem = span_years - yr
        if profile.horizon_type == "PERPETUAL" or not profile.glidepath_enabled:
            progress = 0.0
        else:
            # Smooth concave de-risking curve accelerating in the final 10 years before goal date.
            frac = yr / max(span_years, 1)
            progress = float(np.power(frac, 1.55))

        vol_cap = start_vol - (start_vol - end_vol) * progress
        eq_cap = start_eq - (start_eq - end_eq) * progress
        sat_cap = start_sat - (start_sat - end_sat) * progress
        def_floor = max(0.0, 1.0 - eq_cap)

        rows.append(
            {
                "year": yr,
                "remaining_years": rem,
                "max_volatility_pct": round(vol_cap * 100.0, 2),
                "max_equity_pct": round(eq_cap * 100.0, 2),
                "min_defensive_pct": round(def_floor * 100.0, 2),
                "satellite_cap_pct": round(sat_cap, 2),
            }
        )
    return pd.DataFrame(rows)
