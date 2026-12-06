"""Typed Pydantic v2 contracts for the Decision Journal, Override Governance & Shadow NAV Ledger."""

from __future__ import annotations

from datetime import date
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

TradeAction = Literal["BUY", "SELL", "HOLD"]


class DecisionProposal(BaseModel):
    """Input proposal submitted from Stage 3 or Stage 4 to commit an auditable portfolio decision."""

    client_id: int = Field(ge=1)
    ips_version_id: int = Field(ge=1)
    decision_date: date
    solver_method: str = Field(min_length=1, max_length=32)
    portfolio_value_usd: float = Field(gt=0.0)
    policy_saa_weights: dict[str, float]
    system_optimal_weights: dict[str, float]
    approved_weights: dict[str, float]
    est_slippage_bps: float = Field(default=10.0, ge=0.0, le=100.0)
    no_trade_buffer_pct: float = Field(default=0.5, ge=0.0, le=5.0)
    signal_as_of_date: date | None = None
    signal_snapshot_summary: dict[str, Any] = Field(default_factory=dict)
    override_thesis: str = Field(default="")

    @field_validator("policy_saa_weights", "system_optimal_weights", "approved_weights", mode="before")
    @classmethod
    def _clean_weight_map(cls, value: dict[str, float]) -> dict[str, float]:
        if not value:
            return {}
        return {str(k).strip().upper(): float(v) for k, v in value.items()}


class PaperTradeSpec(BaseModel):
    """Single simulated execution fill derived from prior vs. approved portfolio weights."""

    trade_date: date
    ticker: str
    action: TradeAction
    prior_weight: float
    target_weight: float
    delta_weight: float
    notional_usd: float = Field(ge=0.0)
    exec_price: float | None = None
    est_slippage_bps: float = Field(default=0.0, ge=0.0)


class ShadowNavMetrics(BaseModel):
    """Mark-to-market 3-curve Shadow NAV performance and active alpha attribution summary."""

    start_date: date | None = None
    end_date: date | None = None
    trading_days: int = 0
    policy_saa_return_pct: float = 0.0
    pure_system_return_pct: float = 0.0
    discretionary_return_pct: float = 0.0
    spy_return_pct: float = 0.0
    system_signal_alpha_bps: float = 0.0
    human_override_alpha_bps: float = 0.0
    total_active_alpha_bps: float = 0.0
    policy_max_dd_pct: float = 0.0
    system_max_dd_pct: float = 0.0
    discretionary_max_dd_pct: float = 0.0
    spy_max_dd_pct: float = 0.0
    cum_system_friction_bps: float = 0.0
    cum_discretionary_friction_bps: float = 0.0
    override_count: int = 0
    decision_count: int = 0
