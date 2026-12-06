"""Typed Pydantic v2 contracts for the 4-Spoke BigQuery Gold Signal Bus (zero UI imports)."""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field, field_validator

SpokeStatus = Literal["LIVE", "DEGRADED", "OFFLINE"]
CreditDistressTier = Literal["LOW", "WATCH", "ELEVATED", "DISTRESSED", "UNSCORED"]
IpsAssetClass = Literal["Equities", "Sovereign Bonds", "Credit", "Real Assets", "Cash"]
IpsMarket = Literal["US", "India", "Dev Ex-US", "EM"]

ALL_IPS_ASSET_CLASSES: tuple[IpsAssetClass, ...] = (
    "Equities",
    "Sovereign Bonds",
    "Credit",
    "Real Assets",
    "Cash",
)
ALL_IPS_MARKETS: tuple[IpsMarket, ...] = ("US", "India", "Dev Ex-US", "EM")


def _clean_opt_float(val: object) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if f != f:  # NaN check without importing math/numpy
        return None
    return f


def _clean_opt_int(val: object) -> int | None:
    if val is None:
        return None
    try:
        f = float(val)
        if f != f:
            return None
        return int(f)
    except (TypeError, ValueError):
        return None


def _clean_opt_date(val: object) -> date | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    text = str(val).strip()
    if not text or text.lower() in {"nat", "nan", "none"}:
        return None
    return date.fromisoformat(text[:10])


class SpokeHealthStatus(BaseModel):
    """Telemetry health summary for a single Gold BigQuery Signal Bus spoke."""

    spoke_name: str
    dataset_table: str
    as_of_date: date | None = None
    row_count: int = Field(default=0, ge=0)
    dq_pass_count: int = Field(default=0, ge=0)
    status: SpokeStatus = "OFFLINE"
    message: str = ""

    @property
    def dq_pass_rate(self) -> float:
        if self.row_count <= 0:
            return 0.0
        return min(max(self.dq_pass_count / self.row_count, 0.0), 1.0)


class MacroForecastPoint(BaseModel):
    """Single horizon step along a region's 18M forward Kalman cycle trajectory."""

    forecast_origin_date: date
    target_date: date
    horizon_months: int = Field(ge=1)
    cycle_level_pred: float
    cycle_velocity_pred: float
    phase_angle_pred: float
    amplitude_pred: float
    phase_label_pred: str
    forecast_std: float = 0.0
    level_ci_low: float = 0.0
    level_ci_high: float = 0.0

    @field_validator("forecast_origin_date", "target_date", mode="before")
    @classmethod
    def _parse_dates(cls, v: object) -> date:
        parsed = _clean_opt_date(v)
        if parsed is None:
            raise ValueError(f"Invalid forecast date: {v!r}")
        return parsed


class MacroRegionSignal(BaseModel):
    """Latest macroeconomic cycle phase row + 18M forward forecast path per region."""

    as_of_date: date
    region_code: str
    region_name: str
    is_aggregate: bool = False
    benchmark_etf: str = ""
    cycle_level: float
    cycle_velocity: float
    phase_angle_deg: float
    amplitude: float
    phase_label: str
    inflation_z: float = 0.0
    kalman_var: float = 0.0
    recession_prob: float = 0.0
    rec_prob_3m: float = 0.0
    rec_prob_6m: float = 0.0
    rec_prob_12m: float = 0.0
    rec_prob_18m: float = 0.0
    global_sync_index: float = 0.0
    model_version: str = ""
    forecast_path: list[MacroForecastPoint] = Field(default_factory=list)

    @field_validator("as_of_date", mode="before")
    @classmethod
    def _parse_as_of(cls, v: object) -> date:
        parsed = _clean_opt_date(v)
        if parsed is None:
            raise ValueError(f"Invalid macro as_of_date: {v!r}")
        return parsed

    @field_validator("region_code", "benchmark_etf", mode="before")
    @classmethod
    def _upper_code(cls, v: object) -> str:
        return str(v or "").strip().upper()


class EtfSignal(BaseModel):
    """Gold Core ETF record from signals_market.v1_etf_universe."""

    as_of_date: date
    ticker: str
    name: str
    asset_class: str
    sub_class: str = ""
    region_code: str = "USA"
    benchmark_symbol: str = "SPY"
    sleeve: str = ""
    latest_close: float | None = None
    latest_adj_close: float | None = None
    obs_days: int | None = None
    beta_raw: float | None = None
    beta_blume: float | None = None
    beta_r_squared: float | None = None
    rate_beta_10y: float | None = None
    vol_252d: float | None = None
    return_1m: float | None = None
    return_3m: float | None = None
    return_1y: float | None = None
    return_3y_cagr: float | None = None
    sharpe_1y: float | None = None
    max_drawdown_1y: float | None = None
    max_drawdown_3y: float | None = None
    expense_ratio: float | None = None
    aum_usd: float | None = None
    dividend_yield: float | None = None
    holdings_turnover: float | None = None
    pe_ratio: float | None = None
    pb_ratio: float | None = None
    top_sector: str | None = None
    top_sector_weight: float | None = None
    equity_weight: float | None = None
    bond_weight: float | None = None
    ig_bond_pct: float | None = None
    dq_passed: bool = True
    contract_version: str = ""

    @field_validator("as_of_date", mode="before")
    @classmethod
    def _parse_date(cls, v: object) -> date:
        parsed = _clean_opt_date(v)
        if parsed is None:
            raise ValueError(f"Invalid ETF as_of_date: {v!r}")
        return parsed

    @field_validator("ticker", "region_code", "benchmark_symbol", mode="before")
    @classmethod
    def _upper_str(cls, v: object) -> str:
        return str(v or "").strip().upper()

    @field_validator("top_sector", mode="before")
    @classmethod
    def _clean_opt_str(cls, v: object) -> str | None:
        if v is None:
            return None
        if isinstance(v, float) and v != v:
            return None
        text = str(v).strip()
        return None if not text or text.lower() in {"nan", "none", "<na>"} else text

    @field_validator("sub_class", "sleeve", "contract_version", mode="before")
    @classmethod
    def _clean_etf_text(cls, v: object) -> str:
        if v is None or (isinstance(v, float) and v != v):
            return ""
        text = str(v).strip()
        return "" if text.lower() in {"nan", "none", "<na>"} else text

    @field_validator(
        "latest_close",
        "latest_adj_close",
        "beta_raw",
        "beta_blume",
        "beta_r_squared",
        "rate_beta_10y",
        "vol_252d",
        "return_1m",
        "return_3m",
        "return_1y",
        "return_3y_cagr",
        "sharpe_1y",
        "max_drawdown_1y",
        "max_drawdown_3y",
        "expense_ratio",
        "aum_usd",
        "dividend_yield",
        "holdings_turnover",
        "pe_ratio",
        "pb_ratio",
        "top_sector_weight",
        "equity_weight",
        "bond_weight",
        "ig_bond_pct",
        mode="before",
    )
    @classmethod
    def _coerce_floats(cls, v: object) -> float | None:
        return _clean_opt_float(v)

    @field_validator("obs_days", mode="before")
    @classmethod
    def _coerce_int(cls, v: object) -> int | None:
        return _clean_opt_int(v)

    @property
    def ips_asset_class(self) -> IpsAssetClass:
        """Map BigQuery ETF asset_class + sleeve onto the 5 canonical IPS asset classes."""
        ac = self.asset_class.strip().lower()
        sl = self.sleeve.strip().lower()
        sub = self.sub_class.strip().lower()
        if ac in {"equity", "equities"}:
            return "Equities"
        if "real" in ac or "commod" in ac or "reit" in sub:
            return "Real Assets"
        if "cash" in sl or "cash" in sub or "t-bill" in sub or self.ticker in {"SHV", "SGOV", "BIL"}:
            return "Cash"
        if "credit" in sl or "credit" in sub or self.ticker in {"HYG", "LQD"}:
            return "Credit"
        return "Sovereign Bonds"


class EquityFactorSignal(BaseModel):
    """Gold single-stock fundamental factor row from signals_equity.v1_fundamental_factors."""

    as_of_date: date | None = None
    price_date: date | None = None
    security_id: str
    ticker: str
    company_name: str = ""
    market: str
    exchange: str = ""
    currency: str = "USD"
    canonical_sector: str = "Unclassified"
    analysis_template: str = ""
    global_usd_cap_tier: str = ""
    market_cap_usd: float | None = None
    close_price: float | None = None
    beta_blume: float | None = None
    beta_raw: float | None = None
    beta_r_squared: float | None = None
    cost_of_equity: float | None = None
    wacc: float | None = None
    pe_ratio: float | None = None
    pb_ratio: float | None = None
    ev_to_ebitda: float | None = None
    roic_minus_wacc: float | None = None
    roe_minus_ke: float | None = None
    piotroski_pct: float | None = None
    sloan_accruals_ratio: float | None = None
    cfo_to_ebitda: float | None = None
    value_z: float | None = None
    quality_z: float | None = None
    fcf_integrity_z: float | None = None
    composite_alpha_z: float | None = None
    composite_alpha_pct_rank: float | None = None
    # Normalized to 0..100 percentage scale regardless of whether source emits 0..1 or 0..100.
    factor_coverage_pct: float = 0.0
    dq_passed: bool = False
    dq_ttm_error_count: int = 0
    dq_ttm_warning_count: int = 0

    @field_validator("as_of_date", "price_date", mode="before")
    @classmethod
    def _parse_dates(cls, v: object) -> date | None:
        return _clean_opt_date(v)

    @field_validator("ticker", "market", mode="before")
    @classmethod
    def _upper_sym(cls, v: object) -> str:
        return str(v or "").strip().upper()

    @field_validator("company_name", "canonical_sector", "exchange", "currency", mode="before")
    @classmethod
    def _clean_text(cls, v: object) -> str:
        if v is None:
            return ""
        text = str(v).strip()
        return "" if text.lower() == "nan" else text

    @field_validator("factor_coverage_pct", mode="before")
    @classmethod
    def _normalize_coverage_pct(cls, v: object) -> float:
        # BigQuery stores factor_coverage_pct on a 0..1 fraction scale; normalize to 0..100 for IPS comparisons.
        val = _clean_opt_float(v)
        if val is None:
            return 0.0
        if 0.0 <= val <= 1.0:
            return round(val * 100.0, 4)
        return round(min(max(val, 0.0), 100.0), 4)

    @field_validator(
        "market_cap_usd",
        "close_price",
        "beta_blume",
        "beta_raw",
        "beta_r_squared",
        "cost_of_equity",
        "wacc",
        "pe_ratio",
        "pb_ratio",
        "ev_to_ebitda",
        "roic_minus_wacc",
        "roe_minus_ke",
        "piotroski_pct",
        "sloan_accruals_ratio",
        "cfo_to_ebitda",
        "value_z",
        "quality_z",
        "fcf_integrity_z",
        "composite_alpha_z",
        "composite_alpha_pct_rank",
        mode="before",
    )
    @classmethod
    def _coerce_floats(cls, v: object) -> float | None:
        return _clean_opt_float(v)

    @field_validator("dq_ttm_error_count", "dq_ttm_warning_count", mode="before")
    @classmethod
    def _coerce_ints(cls, v: object) -> int:
        parsed = _clean_opt_int(v)
        return parsed if parsed is not None else 0

    @property
    def ips_market(self) -> str:
        """Map BigQuery market code ('US', 'IN') onto canonical IPS market label."""
        if self.market == "IN":
            return "India"
        if self.market == "US":
            return "US"
        return self.market


class CreditIssuerSignal(BaseModel):
    """Gold issuer default-risk record from signals_credit.v1_default_risk."""

    as_of_date: date | None = None
    security_id: str
    ticker: str
    company_name: str = ""
    market: str
    currency: str = "USD"
    canonical_sector: str = ""
    scoring_method: str = ""
    is_template_guarded: bool = False
    pd_12m: float | None = None
    pd_12m_fundamental: float | None = None
    pd_12m_merton: float | None = None
    distance_to_default: float | None = None
    equity_vol_252d: float | None = None
    expected_credit_loss_1y: float | None = None
    distress_tier: CreditDistressTier = "UNSCORED"
    credit_risk_z: float | None = None
    shadow_notch: float | None = None
    shadow_rating: str = ""
    p_ig: float | None = None
    fundamental_feature_coverage_pct: float | None = None
    merton_status: str = ""
    dq_passed: bool = False

    @field_validator("as_of_date", mode="before")
    @classmethod
    def _parse_date(cls, v: object) -> date | None:
        return _clean_opt_date(v)

    @field_validator("ticker", "market", mode="before")
    @classmethod
    def _upper_sym(cls, v: object) -> str:
        return str(v or "").strip().upper()

    @field_validator("distress_tier", mode="before")
    @classmethod
    def _normalize_tier(cls, v: object) -> CreditDistressTier:
        if v is None:
            return "UNSCORED"
        text = str(v).strip().upper()
        if text in {"LOW", "WATCH", "ELEVATED", "DISTRESSED"}:
            return text  # type: ignore[return-value]
        return "UNSCORED"

    @field_validator(
        "company_name",
        "currency",
        "canonical_sector",
        "scoring_method",
        "shadow_rating",
        "merton_status",
        mode="before",
    )
    @classmethod
    def _clean_text(cls, v: object) -> str:
        if v is None:
            return ""
        text = str(v).strip()
        return "" if text.lower() == "nan" else text

    @field_validator(
        "pd_12m",
        "pd_12m_fundamental",
        "pd_12m_merton",
        "distance_to_default",
        "equity_vol_252d",
        "expected_credit_loss_1y",
        "credit_risk_z",
        "shadow_notch",
        "p_ig",
        "fundamental_feature_coverage_pct",
        mode="before",
    )
    @classmethod
    def _coerce_floats(cls, v: object) -> float | None:
        return _clean_opt_float(v)

    @field_validator("is_template_guarded", "dq_passed", mode="before")
    @classmethod
    def _coerce_bool(cls, v: object) -> bool:
        if v is None:
            return False
        if isinstance(v, float) and v != v:
            return False
        return bool(v)


class CreditSpreadPoint(BaseModel):
    """Daily US credit spread observation from signals_credit.v1_market_spreads."""

    trade_date: date
    hy_oas_bps: float | None = None
    ig_oas_bps: float | None = None
    bbb_oas_bps: float | None = None
    moodys_baa_10y_bps: float | None = None
    moodys_aaa_10y_bps: float | None = None
    hy_ig_spread_bps: float | None = None
    baa_aaa_spread_bps: float | None = None
    hy_oas_z_1y: float | None = None
    hy_oas_pctile_1y: float | None = None
    hy_oas_z_3y: float | None = None
    hy_oas_pctile_3y: float | None = None
    ig_oas_z_1y: float | None = None
    ig_oas_pctile_1y: float | None = None
    baa_10y_z_1y: float | None = None
    baa_10y_pctile_1y: float | None = None
    baa_10y_z_3y: float | None = None
    baa_10y_pctile_3y: float | None = None
    spread_regime: str = "NEUTRAL"

    @field_validator("trade_date", mode="before")
    @classmethod
    def _parse_date(cls, v: object) -> date:
        parsed = _clean_opt_date(v)
        if parsed is None:
            raise ValueError(f"Invalid trade_date: {v!r}")
        return parsed

    @field_validator("spread_regime", mode="before")
    @classmethod
    def _clean_regime(cls, v: object) -> str:
        if v is None:
            return "NEUTRAL"
        text = str(v).strip().upper()
        return text if text and text != "NAN" else "NEUTRAL"

    @field_validator(
        "hy_oas_bps",
        "ig_oas_bps",
        "bbb_oas_bps",
        "moodys_baa_10y_bps",
        "moodys_aaa_10y_bps",
        "hy_ig_spread_bps",
        "baa_aaa_spread_bps",
        "hy_oas_z_1y",
        "hy_oas_pctile_1y",
        "hy_oas_z_3y",
        "hy_oas_pctile_3y",
        "ig_oas_z_1y",
        "ig_oas_pctile_1y",
        "baa_10y_z_1y",
        "baa_10y_pctile_1y",
        "baa_10y_z_3y",
        "baa_10y_pctile_3y",
        mode="before",
    )
    @classmethod
    def _coerce_floats(cls, v: object) -> float | None:
        return _clean_opt_float(v)


class SignalBusSnapshot(BaseModel):
    """Unified typed snapshot across all 4 Gold BigQuery Signal Bus spokes."""

    macro_regions: list[MacroRegionSignal] = Field(default_factory=list)
    etfs: list[EtfSignal] = Field(default_factory=list)
    equities: list[EquityFactorSignal] = Field(default_factory=list)
    credit_issuers: list[CreditIssuerSignal] = Field(default_factory=list)
    credit_spreads: list[CreditSpreadPoint] = Field(default_factory=list)
    health: list[SpokeHealthStatus] = Field(default_factory=list)
    fetched_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    source_mode: SpokeStatus = "LIVE"

    @property
    def total_bus_assets(self) -> int:
        return len(self.etfs) + len(self.equities)

    @property
    def live_spoke_count(self) -> int:
        return sum(1 for h in self.health if h.status == "LIVE")

    @property
    def latest_as_of_date(self) -> date | None:
        dates = [h.as_of_date for h in self.health if h.as_of_date is not None]
        return max(dates) if dates else None

    def credit_by_security_id(self) -> dict[str, CreditIssuerSignal]:
        return {c.security_id: c for c in self.credit_issuers}

    def credit_by_ticker(self) -> dict[str, CreditIssuerSignal]:
        return {c.ticker: c for c in self.credit_issuers}

    def etf_tickers(self) -> set[str]:
        return {e.ticker for e in self.etfs}

    @classmethod
    def offline_fallback(cls, reason: str = "BigQuery Signal Bus unreachable") -> "SignalBusSnapshot":
        """Graceful empty snapshot when BigQuery is unavailable so UI never crashes."""
        spokes = [
            SpokeHealthStatus(
                spoke_name="Macro Cycle",
                dataset_table="signals_macro.v1_cycle_phase_monthly",
                status="OFFLINE",
                message=reason,
            ),
            SpokeHealthStatus(
                spoke_name="Equity Factors",
                dataset_table="signals_equity.v1_fundamental_factors",
                status="OFFLINE",
                message=reason,
            ),
            SpokeHealthStatus(
                spoke_name="Credit Risk & Spreads",
                dataset_table="signals_credit.v1_default_risk",
                status="OFFLINE",
                message=reason,
            ),
            SpokeHealthStatus(
                spoke_name="Core ETFs & Prices",
                dataset_table="signals_market.v1_etf_universe",
                status="OFFLINE",
                message=reason,
            ),
        ]
        return cls(health=spokes, source_mode="OFFLINE")
