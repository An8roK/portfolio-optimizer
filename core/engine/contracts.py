"""Typed Pydantic contracts and result structures for the stateless quant engine."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, field_validator, model_validator

OptimizationObjective = Literal["Max Sharpe", "Min Variance", "Target Return"]

# Liquid defensive ETFs eligible to satisfy IPS liquidity sleeve requirements.
DEFAULT_LIQUID_TICKERS: tuple[str, ...] = (
    "SHV",
    "SGOV",
    "BIL",
    "IEF",
    "TLT",
    "BND",
    "AGG",
    "TIP",
    "MUB",
    "GLD",
)


class ConstraintSpec(BaseModel):
    """Typed investment constraint contract accepted by the stateless quant solver.

    Supports both global scalar defaults (used by the freeform sandbox) and granular
    per-ticker overrides, volatility/CVaR risk caps, liquidity sleeve floors, and
    ticker exclusions compiled from an IPS Governance profile.
    """

    tickers: list[str] = Field(
        default_factory=lambda: ["AAPL", "MSFT", "NVDA", "TLT", "GLD"],
        description="Eligible investment universe before exclusions.",
    )
    default_min_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    default_max_weight: float = Field(default=0.40, ge=0.0, le=1.0)
    min_weights: dict[str, float] = Field(
        default_factory=dict,
        description="Per-ticker minimum weight floors (0.0–1.0).",
    )
    max_weights: dict[str, float] = Field(
        default_factory=dict,
        description="Per-ticker maximum weight caps (0.0–1.0).",
    )
    max_volatility: float | None = Field(
        default=None,
        gt=0.0,
        le=2.0,
        description="Optional annualized volatility ceiling (e.g., 0.14 for 14%).",
    )
    max_cvar_95: float | None = Field(
        default=None,
        gt=0.0,
        le=1.0,
        description="Optional daily 95% Historical CVaR loss-magnitude cap (e.g., 0.025 for -2.5%).",
    )
    min_liquidity_pct: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Minimum combined allocation to liquid/defensive sleeve tickers.",
    )
    liquid_tickers: list[str] = Field(
        default_factory=lambda: list(DEFAULT_LIQUID_TICKERS),
        description="Tickers counted toward min_liquidity_pct.",
    )
    excluded_tickers: list[str] = Field(
        default_factory=list,
        description="Tickers explicitly barred from allocation (weight forced to 0%).",
    )
    target_return: float | None = Field(
        default=None,
        ge=-0.50,
        le=2.0,
        description="Optional annualized target return (used when objective='Target Return').",
    )
    rebalance_band_pct: float = Field(
        default=0.05,
        gt=0.0,
        le=0.50,
        description="Absolute drift corridor around target weight triggering rebalance (e.g., 0.05 = +/-5%).",
    )
    objective: OptimizationObjective = Field(default="Max Sharpe")
    risk_free_rate: float = Field(default=0.0425, ge=0.0, le=0.25)
    lookback_years: int = Field(default=5, ge=1, le=10)
    use_ledoit_wolf: bool = Field(
        default=True,
        description="Use Ledoit-Wolf analytical covariance shrinkage for out-of-sample stability.",
    )
    # Phase 1 Hub-and-Spoke optional governance & Signal Bus funnel controls (backward-compatible defaults).
    horizon_type: Literal["FINITE", "PERPETUAL"] = Field(default="FINITE")
    eligible_asset_classes: list[str] = Field(
        default_factory=lambda: ["Equities", "Sovereign Bonds", "Credit", "Real Assets", "Cash"]
    )
    eligible_markets: list[str] = Field(
        default_factory=lambda: ["US", "India", "Dev Ex-US", "EM"]
    )
    credit_veto_tier: Literal["NONE", "DISTRESSED", "ELEVATED", "WATCH"] = Field(
        default="ELEVATED"
    )
    max_satellite_holdings: int = Field(default=10, ge=0, le=20)
    satellite_sleeve_cap_pct: float = Field(default=20.0, ge=0.0, le=40.0)
    min_factor_coverage_pct: float = Field(default=50.0, ge=0.0, le=100.0)
    taa_tilt_budget_pct: float = Field(default=10.0, ge=0.0, le=15.0)
    est_slippage_bps: float = Field(default=10.0, ge=0.0, le=50.0)
    no_trade_buffer_pct: float = Field(default=0.5, ge=0.0, le=3.0)
    rebalance_cadence: Literal["Monthly", "Quarterly", "Threshold-Only"] = Field(
        default="Quarterly"
    )
    glidepath_enabled: bool = Field(default=True)
    archetype_name: str | None = Field(default=None)
    optimization_method: str = Field(default="bl_mvo")

    @field_validator("tickers", "excluded_tickers", "liquid_tickers", mode="before")
    @classmethod
    def _normalize_ticker_lists(cls, value: list[str] | tuple[str, ...] | None) -> list[str]:
        if not value:
            return []
        return list(dict.fromkeys(str(t).strip().upper() for t in value if str(t).strip()))

    @field_validator("min_weights", "max_weights", mode="before")
    @classmethod
    def _normalize_weight_dicts(cls, value: dict[str, float] | None) -> dict[str, float]:
        if not value:
            return {}
        return {str(k).strip().upper(): float(v) for k, v in value.items()}

    @model_validator(mode="after")
    def _check_default_bounds(self) -> "ConstraintSpec":
        if self.default_min_weight > self.default_max_weight + 1e-12:
            raise ValueError(
                f"default_min_weight ({self.default_min_weight:.1%}) cannot exceed "
                f"default_max_weight ({self.default_max_weight:.1%})."
            )
        for t, w in self.min_weights.items():
            if not (0.0 <= w <= 1.0):
                raise ValueError(f"min_weights[{t}] must be in [0, 1], got {w}.")
        for t, w in self.max_weights.items():
            if not (0.0 <= w <= 1.0):
                raise ValueError(f"max_weights[{t}] must be in [0, 1], got {w}.")
        return self

    def effective_tickers(self, universe: list[str] | None = None) -> list[str]:
        """Return active tradable tickers after removing excluded symbols."""
        base = universe if universe is not None else self.tickers
        excluded = set(self.excluded_tickers)
        return [t for t in base if t not in excluded]

    def resolve_bounds(self, tickers: list[str]) -> tuple[np.ndarray, np.ndarray]:
        """Resolve per-asset (lower_bounds, upper_bounds) arrays for a concrete ticker ordering."""
        excluded = set(self.excluded_tickers)
        lows = np.empty(len(tickers), dtype=float)
        highs = np.empty(len(tickers), dtype=float)

        for idx, ticker in enumerate(tickers):
            if ticker in excluded:
                lows[idx] = 0.0
                highs[idx] = 0.0
            else:
                lo = self.min_weights.get(ticker, self.default_min_weight)
                hi = self.max_weights.get(ticker, self.default_max_weight)
                lows[idx] = lo
                highs[idx] = hi
        return lows, highs

    def liquid_mask(self, tickers: list[str]) -> np.ndarray:
        """Boolean mask identifying which tickers in the universe count as liquid reserves."""
        liquid_set = set(self.liquid_tickers)
        excluded = set(self.excluded_tickers)
        return np.array([(t in liquid_set and t not in excluded) for t in tickers], dtype=bool)


@dataclass(frozen=True)
class ReturnStats:
    """Daily simple returns and annualized mean/covariance statistics."""

    tickers: list[str]
    daily_returns: pd.DataFrame
    mean_returns: pd.Series
    cov_matrix: pd.DataFrame
    corr_matrix: pd.DataFrame
    shrinkage_delta: float = 0.0


@dataclass(frozen=True)
class PortfolioResult:
    """Solved portfolio allocation and annualized risk/return summary."""

    name: str
    weights: pd.Series
    expected_return: float
    volatility: float
    sharpe_ratio: float
    binding_constraints: tuple[str, ...] = ()


@dataclass(frozen=True)
class SensitivityResult:
    """Grid of optimal Max Sharpe ratios and weights across lookback windows and risk-free rates."""

    lookback_labels: list[str]
    risk_free_rates: list[float]
    sharpe_matrix: pd.DataFrame
    weights_by_cell: dict[tuple[str, float], pd.Series]


@dataclass(frozen=True)
class RegimeMetrics:
    """Performance breakdown for a single historical market regime."""

    regime_name: str
    start_date: str
    end_date: str
    trading_days: int
    portfolio_return: float
    spy_return: float
    portfolio_volatility: float
    portfolio_max_drawdown: float
    spy_max_drawdown: float
