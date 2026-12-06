"""Deterministic compiler translating RRTTLLU client profiles into ConstraintSpec contracts."""

from __future__ import annotations

from core.engine.contracts import DEFAULT_LIQUID_TICKERS, ConstraintSpec
from core.ips.intake import (
    RISK_ORDER,
    ConflictFlag,
    RiskLevel,
    RRTTLLUProfile,
    detect_policy_conflicts,
)

# Institutional annualized volatility ceilings by governing risk tier.
_TIER_MAX_VOL: dict[RiskLevel, float] = {
    "Low": 0.11,
    "Moderate": 0.16,
    "High": 0.24,
}

# Daily 95% Historical CVaR loss-magnitude ceilings by governing risk tier.
_TIER_MAX_CVAR: dict[RiskLevel, float] = {
    "Low": 0.022,
    "Moderate": 0.034,
    "High": 0.052,
}

# Default single-asset max concentration cap by governing risk tier.
_TIER_SINGLE_CAP: dict[RiskLevel, float] = {
    "Low": 0.35,
    "Moderate": 0.35,
    "High": 0.40,
}


def governing_risk_tier(profile: RRTTLLUProfile) -> RiskLevel:
    """Return the lower (more conservative) of risk ability and risk willingness."""
    if RISK_ORDER[profile.risk_ability] <= RISK_ORDER[profile.risk_willingness]:
        return profile.risk_ability
    return profile.risk_willingness


def compile_ips_to_constraints(
    profile: RRTTLLUProfile,
) -> tuple[ConstraintSpec, list[ConflictFlag]]:
    """Deterministically compile an RRTTLLU profile into a validated ConstraintSpec + conflicts."""
    tier = governing_risk_tier(profile)

    # 1. Volatility ceiling: governed by risk tier, drawdown tolerance, and short-horizon buffer.
    drawdown_implied_vol = max(profile.max_acceptable_drawdown / 2.15, 0.07)
    base_vol_cap = min(_TIER_MAX_VOL[tier], drawdown_implied_vol)

    if profile.horizon_years <= 3:
        base_vol_cap = min(base_vol_cap, 0.11)
    elif profile.horizon_years <= 5:
        base_vol_cap = min(base_vol_cap, 0.14)

    max_volatility = (
        profile.max_volatility_override
        if profile.max_volatility_override is not None
        else round(base_vol_cap, 4)
    )

    # 2. Tail-risk 95% daily CVaR cap scaled conservatively with drawdown tolerance.
    max_cvar_95 = round(min(_TIER_MAX_CVAR[tier], max(profile.max_acceptable_drawdown * 0.15, 0.015)), 4)

    # 3. Liquidity floor: combine 12-month cash need, emergency reserve, and milestones <= 2 years.
    near_milestones = sum(m.amount for m in profile.milestones if m.year <= 2)
    cash_need_pct = (profile.near_term_cash_need_12m + 0.5 * near_milestones) / max(
        profile.portfolio_value, 1.0
    )
    min_liquidity_pct = round(min(max(cash_need_pct + profile.emergency_reserve_pct, 0.0), 0.75), 4)

    # 4. Per-asset bounds & exclusions.
    eligible_tickers = [
        t for t in profile.investment_universe if t not in set(profile.excluded_tickers)
    ]
    n_eligible = max(len(eligible_tickers), 1)
    # Guarantee N * default_max_weight >= 1.0 so the compiled box bounds remain mathematically feasible.
    raw_cap = min(profile.single_issuer_cap, _TIER_SINGLE_CAP[tier])
    feasible_floor_cap = min(1.0, (1.0 / n_eligible) + 0.05)
    default_max_weight = round(max(raw_cap, feasible_floor_cap), 4)

    max_weights: dict[str, float] = {}
    min_weights: dict[str, float] = {}

    if profile.concentrated_holding_ticker and profile.concentrated_holding_max_pct is not None:
        ticker = profile.concentrated_holding_ticker
        if ticker in eligible_tickers:
            max_weights[ticker] = round(profile.concentrated_holding_max_pct, 4)

    # Ensure liquid tickers have enough cap headroom to meet min_liquidity_pct if needed.
    liquid_in_universe = [t for t in eligible_tickers if t in set(DEFAULT_LIQUID_TICKERS)]
    if min_liquidity_pct > 0.0 and liquid_in_universe:
        needed_per_liquid = min(1.0, (min_liquidity_pct / len(liquid_in_universe)) + 0.05)
        for lt in liquid_in_universe:
            if default_max_weight < needed_per_liquid:
                max_weights[lt] = round(max(max_weights.get(lt, default_max_weight), needed_per_liquid), 4)

    # 5. Assemble typed ConstraintSpec.
    target_return = (
        round(profile.target_annual_return, 4)
        if profile.objective_mode == "Target Return"
        else None
    )

    spec = ConstraintSpec(
        tickers=profile.investment_universe,
        default_min_weight=0.0,
        default_max_weight=default_max_weight,
        min_weights=min_weights,
        max_weights=max_weights,
        max_volatility=max_volatility,
        max_cvar_95=max_cvar_95,
        min_liquidity_pct=min_liquidity_pct,
        liquid_tickers=list(DEFAULT_LIQUID_TICKERS),
        excluded_tickers=profile.excluded_tickers,
        target_return=target_return,
        rebalance_band_pct=profile.rebalance_band_pct,
        objective=profile.objective_mode,
        risk_free_rate=profile.risk_free_rate,
        lookback_years=profile.lookback_years,
        use_ledoit_wolf=True,
        horizon_type=profile.horizon_type,
        eligible_asset_classes=list(profile.eligible_asset_classes),
        eligible_markets=list(profile.eligible_markets),
        credit_veto_tier=profile.credit_veto_tier,
        max_satellite_holdings=profile.max_satellite_holdings,
        satellite_sleeve_cap_pct=profile.satellite_sleeve_cap_pct,
        min_factor_coverage_pct=profile.min_factor_coverage_pct,
        taa_tilt_budget_pct=profile.taa_tilt_budget_pct,
        est_slippage_bps=profile.est_slippage_bps,
        no_trade_buffer_pct=profile.no_trade_buffer_pct,
        rebalance_cadence=profile.rebalance_cadence,
        glidepath_enabled=profile.glidepath_enabled,
        archetype_name=profile.archetype_name,
        optimization_method=profile.optimization_method,
    )

    conflicts = detect_policy_conflicts(profile, compiled_spec=spec)
    return spec, conflicts
