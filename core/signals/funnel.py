"""Deterministic 5-stage Subtractive Universe Funnel narrowing the 220-asset Signal Bus."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from core.signals.contracts import (
    ALL_IPS_ASSET_CLASSES,
    ALL_IPS_MARKETS,
    CreditDistressTier,
    CreditIssuerSignal,
    EquityFactorSignal,
    EtfSignal,
    SignalBusSnapshot,
)

FunnelAssetStatus = Literal["CORE", "SELECTED_SATELLITE", "ELIGIBLE_BENCH", "FILTERED_OUT"]
CreditVetoTier = Literal["NONE", "DISTRESSED", "ELEVATED", "WATCH"]

# Ordered severity ranks used for strict deterministic credit distress vetoes.
DISTRESS_SEVERITY: dict[str, int] = {
    "LOW": 0,
    "WATCH": 1,
    "ELEVATED": 2,
    "DISTRESSED": 3,
    "UNSCORED": 99,
}

VETO_MIN_SEVERITY: dict[CreditVetoTier, int | None] = {
    "NONE": None,
    "DISTRESSED": 3,
    "ELEVATED": 2,
    "WATCH": 1,
}

# Explicit region_code -> market group mapping for the 28-ETF universe.
_DEV_EX_US_REGIONS: frozenset[str] = frozenset({"CAN", "DEU", "FRA", "GBR", "JPN", "G4E", "DEV_EX_US"})
_EM_REGIONS: frozenset[str] = frozenset({"BRA", "CHN", "KOR", "EM"})


def etf_matches_markets(etf: EtfSignal, eligible_markets: set[str]) -> bool:
    """Return True if an ETF's geographic exposure is permitted by the client's eligible markets."""
    if not eligible_markets:
        return False
    code = etf.region_code.upper()
    if code == "USA":
        return "US" in eligible_markets
    if code == "IND":
        return "India" in eligible_markets
    if code in _DEV_EX_US_REGIONS:
        return "Dev Ex-US" in eligible_markets
    if code in _EM_REGIONS:
        return "EM" in eligible_markets
    if code == "GLOBAL_EX_US":
        return bool(eligible_markets & {"Dev Ex-US", "EM", "India"})
    if code in {"G20", "GLOBAL_SYNC"}:
        # Global Real Asset hedges (GLD, PDBC) are market-agnostic; global equity wrappers (ACWI, VT)
        # require multi-market exposure rather than a single-country domestic mandate.
        if etf.ips_asset_class == "Real Assets":
            return True
        return len(eligible_markets) >= 2
    return "US" in eligible_markets


def credit_tier_is_vetoed(
    distress_tier: CreditDistressTier,
    credit_veto_tier: CreditVetoTier,
) -> bool:
    """Return True when an issuer's distress tier breaches the IPS credit veto threshold."""
    threshold = VETO_MIN_SEVERITY[credit_veto_tier]
    if threshold is None:
        return False
    # Any active veto excludes UNSCORED issuers (severity 99) as well as tiers >= threshold.
    return DISTRESS_SEVERITY.get(distress_tier, 99) >= threshold


class FunnelStageCount(BaseModel):
    """Aggregate asset counts surviving a single funnel gate."""

    stage_index: int
    stage_name: str
    total_count: int
    etf_count: int
    equity_count: int
    dropped_count: int = 0
    description: str = ""


class FunnelAssetAudit(BaseModel):
    """Per-asset audit trail explaining why every asset in the 220-asset bus passed or failed."""

    ticker: str
    name: str
    asset_type: Literal["ETF", "EQUITY"]
    ips_asset_class: str
    market_label: str
    sector_or_sleeve: str
    dq_passed: bool
    factor_coverage_pct: float | None = None
    composite_alpha_z: float | None = None
    distress_tier: str | None = None
    pd_12m: float | None = None
    status: FunnelAssetStatus
    dropped_at_stage: str | None = None
    reason: str


class UniverseFunnelResult(BaseModel):
    """Complete deterministic output of the 5-stage Subtractive Universe Funnel."""

    stages: list[FunnelStageCount]
    core_etfs: list[EtfSignal] = Field(default_factory=list)
    selected_satellites: list[EquityFactorSignal] = Field(default_factory=list)
    eligible_bench_equities: list[EquityFactorSignal] = Field(default_factory=list)
    audit_rows: list[FunnelAssetAudit] = Field(default_factory=list)

    @property
    def active_tickers(self) -> list[str]:
        return [e.ticker for e in self.core_etfs] + [q.ticker for q in self.selected_satellites]

    @property
    def active_count(self) -> int:
        return len(self.core_etfs) + len(self.selected_satellites)

    def status_by_ticker(self) -> dict[str, FunnelAssetStatus]:
        return {row.ticker: row.status for row in self.audit_rows}

    def audit_by_ticker(self) -> dict[str, FunnelAssetAudit]:
        return {row.ticker: row for row in self.audit_rows}


def evaluate_universe_funnel(
    snapshot: SignalBusSnapshot,
    eligible_asset_classes: list[str] | tuple[str, ...] = ALL_IPS_ASSET_CLASSES,
    eligible_markets: list[str] | tuple[str, ...] = ALL_IPS_MARKETS,
    min_factor_coverage_pct: float = 50.0,
    credit_veto_tier: CreditVetoTier = "ELEVATED",
    excluded_tickers: list[str] | tuple[str, ...] = (),
    max_satellite_holdings: int = 10,
    satellite_sleeve_cap_pct: float = 20.0,
) -> UniverseFunnelResult:
    """Narrow the full Signal Bus (28 ETFs + 192 Equities) deterministically through 5 IPS gates."""
    ac_set = set(eligible_asset_classes)
    mkt_set = set(eligible_markets)
    excl_set = {t.strip().upper() for t in excluded_tickers if str(t).strip()}
    effective_sat_limit = 0 if satellite_sleeve_cap_pct <= 0.0 else max(int(max_satellite_holdings), 0)

    credit_by_sid: dict[str, CreditIssuerSignal] = snapshot.credit_by_security_id()
    credit_by_tkr: dict[str, CreditIssuerSignal] = snapshot.credit_by_ticker()

    total_etfs = len(snapshot.etfs)
    total_eqs = len(snapshot.equities)
    stage0_total = total_etfs + total_eqs

    audit_rows: list[FunnelAssetAudit] = []

    # --- ETF Pipeline ---
    etf_s1: list[EtfSignal] = []
    etf_s2: list[EtfSignal] = []
    etf_s3: list[EtfSignal] = []
    core_etfs: list[EtfSignal] = []

    for etf in snapshot.etfs:
        ips_ac = etf.ips_asset_class
        # Stage 1: Mandate Scope
        if ips_ac not in ac_set:
            audit_rows.append(
                FunnelAssetAudit(
                    ticker=etf.ticker,
                    name=etf.name,
                    asset_type="ETF",
                    ips_asset_class=ips_ac,
                    market_label=etf.region_code,
                    sector_or_sleeve=etf.sleeve or etf.sub_class,
                    dq_passed=etf.dq_passed,
                    status="FILTERED_OUT",
                    dropped_at_stage="Stage 1: Mandate Scope",
                    reason=f"Asset class '{ips_ac}' excluded by IPS mandate",
                )
            )
            continue
        if not etf_matches_markets(etf, mkt_set):
            audit_rows.append(
                FunnelAssetAudit(
                    ticker=etf.ticker,
                    name=etf.name,
                    asset_type="ETF",
                    ips_asset_class=ips_ac,
                    market_label=etf.region_code,
                    sector_or_sleeve=etf.sleeve or etf.sub_class,
                    dq_passed=etf.dq_passed,
                    status="FILTERED_OUT",
                    dropped_at_stage="Stage 1: Mandate Scope",
                    reason=f"Region '{etf.region_code}' outside eligible IPS markets",
                )
            )
            continue
        etf_s1.append(etf)

        # Stage 2: Data Integrity Gate
        if not etf.dq_passed:
            audit_rows.append(
                FunnelAssetAudit(
                    ticker=etf.ticker,
                    name=etf.name,
                    asset_type="ETF",
                    ips_asset_class=ips_ac,
                    market_label=etf.region_code,
                    sector_or_sleeve=etf.sleeve or etf.sub_class,
                    dq_passed=etf.dq_passed,
                    status="FILTERED_OUT",
                    dropped_at_stage="Stage 2: Data Integrity",
                    reason="ETF failed Gold market-data DQ checks",
                )
            )
            continue
        etf_s2.append(etf)

        # Stage 3: Credit Distress Veto (issuer-level veto applies to equities; ETFs pass through)
        etf_s3.append(etf)

        # Stage 4: Manual Exclusions
        if etf.ticker in excl_set:
            audit_rows.append(
                FunnelAssetAudit(
                    ticker=etf.ticker,
                    name=etf.name,
                    asset_type="ETF",
                    ips_asset_class=ips_ac,
                    market_label=etf.region_code,
                    sector_or_sleeve=etf.sleeve or etf.sub_class,
                    dq_passed=etf.dq_passed,
                    status="FILTERED_OUT",
                    dropped_at_stage="Stage 4: Exclusions & Sleeve Cap",
                    reason="Explicitly excluded in IPS ticker exclusion list",
                )
            )
            continue

        core_etfs.append(etf)
        audit_rows.append(
            FunnelAssetAudit(
                ticker=etf.ticker,
                name=etf.name,
                asset_type="ETF",
                ips_asset_class=ips_ac,
                market_label=etf.region_code,
                sector_or_sleeve=etf.sleeve or etf.sub_class,
                dq_passed=etf.dq_passed,
                status="CORE",
                dropped_at_stage=None,
                reason=f"Core ETF building block ({ips_ac} · {etf.region_code})",
            )
        )

    # --- Equity Pipeline ---
    eq_s1: list[EquityFactorSignal] = []
    eq_s2: list[EquityFactorSignal] = []
    eq_s3: list[tuple[EquityFactorSignal, CreditDistressTier, float | None]] = []
    eq_s4_candidates: list[tuple[EquityFactorSignal, CreditDistressTier, float | None]] = []

    for eq in snapshot.equities:
        cr = credit_by_sid.get(eq.security_id) or credit_by_tkr.get(eq.ticker)
        tier: CreditDistressTier = cr.distress_tier if cr is not None else "UNSCORED"
        pd_12m = cr.pd_12m if cr is not None else None
        mkt_label = eq.ips_market

        # Stage 1: Mandate Scope
        if "Equities" not in ac_set:
            audit_rows.append(
                FunnelAssetAudit(
                    ticker=eq.ticker,
                    name=eq.company_name or eq.ticker,
                    asset_type="EQUITY",
                    ips_asset_class="Equities",
                    market_label=mkt_label,
                    sector_or_sleeve=eq.canonical_sector or "Equity",
                    dq_passed=eq.dq_passed,
                    factor_coverage_pct=eq.factor_coverage_pct,
                    composite_alpha_z=eq.composite_alpha_z,
                    distress_tier=tier,
                    pd_12m=pd_12m,
                    status="FILTERED_OUT",
                    dropped_at_stage="Stage 1: Mandate Scope",
                    reason="Equities asset class disabled in IPS mandate",
                )
            )
            continue
        if mkt_label not in mkt_set:
            audit_rows.append(
                FunnelAssetAudit(
                    ticker=eq.ticker,
                    name=eq.company_name or eq.ticker,
                    asset_type="EQUITY",
                    ips_asset_class="Equities",
                    market_label=mkt_label,
                    sector_or_sleeve=eq.canonical_sector or "Equity",
                    dq_passed=eq.dq_passed,
                    factor_coverage_pct=eq.factor_coverage_pct,
                    composite_alpha_z=eq.composite_alpha_z,
                    distress_tier=tier,
                    pd_12m=pd_12m,
                    status="FILTERED_OUT",
                    dropped_at_stage="Stage 1: Mandate Scope",
                    reason=f"Market '{mkt_label}' excluded by IPS geographic scope",
                )
            )
            continue
        eq_s1.append(eq)

        # Stage 2: Data Integrity Gate
        if not eq.dq_passed:
            audit_rows.append(
                FunnelAssetAudit(
                    ticker=eq.ticker,
                    name=eq.company_name or eq.ticker,
                    asset_type="EQUITY",
                    ips_asset_class="Equities",
                    market_label=mkt_label,
                    sector_or_sleeve=eq.canonical_sector or "Equity",
                    dq_passed=eq.dq_passed,
                    factor_coverage_pct=eq.factor_coverage_pct,
                    composite_alpha_z=eq.composite_alpha_z,
                    distress_tier=tier,
                    pd_12m=pd_12m,
                    status="FILTERED_OUT",
                    dropped_at_stage="Stage 2: Data Integrity",
                    reason="Failed fundamental TTM data quality gate (dq_passed=FALSE)",
                )
            )
            continue
        if eq.factor_coverage_pct + 1e-9 < min_factor_coverage_pct:
            audit_rows.append(
                FunnelAssetAudit(
                    ticker=eq.ticker,
                    name=eq.company_name or eq.ticker,
                    asset_type="EQUITY",
                    ips_asset_class="Equities",
                    market_label=mkt_label,
                    sector_or_sleeve=eq.canonical_sector or "Equity",
                    dq_passed=eq.dq_passed,
                    factor_coverage_pct=eq.factor_coverage_pct,
                    composite_alpha_z=eq.composite_alpha_z,
                    distress_tier=tier,
                    pd_12m=pd_12m,
                    status="FILTERED_OUT",
                    dropped_at_stage="Stage 2: Data Integrity",
                    reason=(
                        f"Factor coverage {eq.factor_coverage_pct:.0f}% below IPS floor "
                        f"{min_factor_coverage_pct:.0f}%"
                    ),
                )
            )
            continue
        if eq.composite_alpha_z is None:
            audit_rows.append(
                FunnelAssetAudit(
                    ticker=eq.ticker,
                    name=eq.company_name or eq.ticker,
                    asset_type="EQUITY",
                    ips_asset_class="Equities",
                    market_label=mkt_label,
                    sector_or_sleeve=eq.canonical_sector or "Equity",
                    dq_passed=eq.dq_passed,
                    factor_coverage_pct=eq.factor_coverage_pct,
                    composite_alpha_z=eq.composite_alpha_z,
                    distress_tier=tier,
                    pd_12m=pd_12m,
                    status="FILTERED_OUT",
                    dropped_at_stage="Stage 2: Data Integrity",
                    reason="Missing composite_alpha_z factor score",
                )
            )
            continue
        eq_s2.append(eq)

        # Stage 3: Credit Distress Veto
        if credit_tier_is_vetoed(tier, credit_veto_tier):
            veto_msg = (
                f"Issuer credit tier '{tier}' excluded by active veto ({credit_veto_tier})"
                if tier != "UNSCORED"
                else f"Issuer credit profile UNSCORED (excluded under {credit_veto_tier} veto)"
            )
            audit_rows.append(
                FunnelAssetAudit(
                    ticker=eq.ticker,
                    name=eq.company_name or eq.ticker,
                    asset_type="EQUITY",
                    ips_asset_class="Equities",
                    market_label=mkt_label,
                    sector_or_sleeve=eq.canonical_sector or "Equity",
                    dq_passed=eq.dq_passed,
                    factor_coverage_pct=eq.factor_coverage_pct,
                    composite_alpha_z=eq.composite_alpha_z,
                    distress_tier=tier,
                    pd_12m=pd_12m,
                    status="FILTERED_OUT",
                    dropped_at_stage="Stage 3: Credit Distress Veto",
                    reason=veto_msg,
                )
            )
            continue
        eq_s3.append((eq, tier, pd_12m))

        # Stage 4a: Manual Exclusions
        if eq.ticker in excl_set:
            audit_rows.append(
                FunnelAssetAudit(
                    ticker=eq.ticker,
                    name=eq.company_name or eq.ticker,
                    asset_type="EQUITY",
                    ips_asset_class="Equities",
                    market_label=mkt_label,
                    sector_or_sleeve=eq.canonical_sector or "Equity",
                    dq_passed=eq.dq_passed,
                    factor_coverage_pct=eq.factor_coverage_pct,
                    composite_alpha_z=eq.composite_alpha_z,
                    distress_tier=tier,
                    pd_12m=pd_12m,
                    status="FILTERED_OUT",
                    dropped_at_stage="Stage 4: Exclusions & Sleeve Cap",
                    reason="Explicitly excluded in IPS ticker exclusion list",
                )
            )
            continue
        eq_s4_candidates.append((eq, tier, pd_12m))

    # Stage 4b: Rank surviving equities by composite_alpha_z descending (deterministic tie-break)
    eq_s4_candidates.sort(
        key=lambda item: (
            -(item[0].composite_alpha_z if item[0].composite_alpha_z is not None else -1e9),
            item[0].ticker,
        )
    )

    selected_satellites: list[EquityFactorSignal] = []
    eligible_bench: list[EquityFactorSignal] = []

    for rank_idx, (eq, tier, pd_12m) in enumerate(eq_s4_candidates, start=1):
        if rank_idx <= effective_sat_limit:
            selected_satellites.append(eq)
            audit_rows.append(
                FunnelAssetAudit(
                    ticker=eq.ticker,
                    name=eq.company_name or eq.ticker,
                    asset_type="EQUITY",
                    ips_asset_class="Equities",
                    market_label=eq.ips_market,
                    sector_or_sleeve=eq.canonical_sector or "Equity",
                    dq_passed=eq.dq_passed,
                    factor_coverage_pct=eq.factor_coverage_pct,
                    composite_alpha_z=eq.composite_alpha_z,
                    distress_tier=tier,
                    pd_12m=pd_12m,
                    status="SELECTED_SATELLITE",
                    dropped_at_stage=None,
                    reason=(
                        f"Selected Satellite #{rank_idx} of {effective_sat_limit} "
                        f"(Alpha Z={eq.composite_alpha_z:+.2f}, Credit={tier})"
                    ),
                )
            )
        else:
            eligible_bench.append(eq)
            bench_reason = (
                "Pure Core-ETF mandate (satellite sleeve disabled / 0 max holdings)"
                if effective_sat_limit == 0
                else f"Eligible bench (#{rank_idx}, outside top-{effective_sat_limit} satellite cap)"
            )
            audit_rows.append(
                FunnelAssetAudit(
                    ticker=eq.ticker,
                    name=eq.company_name or eq.ticker,
                    asset_type="EQUITY",
                    ips_asset_class="Equities",
                    market_label=eq.ips_market,
                    sector_or_sleeve=eq.canonical_sector or "Equity",
                    dq_passed=eq.dq_passed,
                    factor_coverage_pct=eq.factor_coverage_pct,
                    composite_alpha_z=eq.composite_alpha_z,
                    distress_tier=tier,
                    pd_12m=pd_12m,
                    status="ELIGIBLE_BENCH",
                    dropped_at_stage="Stage 4: Exclusions & Sleeve Cap",
                    reason=bench_reason,
                )
            )

    s1_total = len(etf_s1) + len(eq_s1)
    s2_total = len(etf_s2) + len(eq_s2)
    s3_total = len(etf_s3) + len(eq_s3)
    s4_total = len(core_etfs) + len(selected_satellites)

    stages = [
        FunnelStageCount(
            stage_index=0,
            stage_name="0. Total Signal Bus",
            total_count=stage0_total,
            etf_count=total_etfs,
            equity_count=total_eqs,
            dropped_count=0,
            description=f"{total_etfs} Core ETFs + {total_eqs} US/India Equities",
        ),
        FunnelStageCount(
            stage_index=1,
            stage_name="1. Mandate Scope",
            total_count=s1_total,
            etf_count=len(etf_s1),
            equity_count=len(eq_s1),
            dropped_count=stage0_total - s1_total,
            description=f"Asset classes ({len(ac_set)}/5) & markets ({', '.join(sorted(mkt_set)) or 'None'})",
        ),
        FunnelStageCount(
            stage_index=2,
            stage_name="2. DQ & Coverage Gate",
            total_count=s2_total,
            etf_count=len(etf_s2),
            equity_count=len(eq_s2),
            dropped_count=s1_total - s2_total,
            description=f"dq_passed=TRUE & coverage >= {min_factor_coverage_pct:.0f}%",
        ),
        FunnelStageCount(
            stage_index=3,
            stage_name="3. Credit Distress Veto",
            total_count=s3_total,
            etf_count=len(etf_s3),
            equity_count=len(eq_s3),
            dropped_count=s2_total - s3_total,
            description=f"Veto tier: {credit_veto_tier}" + (" (incl. UNSCORED)" if credit_veto_tier != "NONE" else ""),
        ),
        FunnelStageCount(
            stage_index=4,
            stage_name="4. Active Core + Satellite",
            total_count=s4_total,
            etf_count=len(core_etfs),
            equity_count=len(selected_satellites),
            dropped_count=s3_total - s4_total,
            description=(
                f"{len(core_etfs)} Core ETFs + {len(selected_satellites)} Satellites"
                + (f" ({len(eligible_bench)} on bench)" if eligible_bench else "")
            ),
        ),
    ]

    return UniverseFunnelResult(
        stages=stages,
        core_etfs=core_etfs,
        selected_satellites=selected_satellites,
        eligible_bench_equities=eligible_bench,
        audit_rows=audit_rows,
    )
