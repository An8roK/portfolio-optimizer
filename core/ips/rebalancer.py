"""Portfolio drift detection and IPS corridor rebalancing trade generator."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from core.engine.contracts import ConstraintSpec

TradeAction = Literal["BUY", "SELL", "HOLD"]


def compute_clamped_corridor(
    ticker: str,
    target_weight: float,
    spec: ConstraintSpec,
) -> tuple[float, float]:
    """Clamp [target - band, target + band] inside ConstraintSpec hard per-asset [min, max] bounds."""
    symbol = ticker.strip().upper()
    target = max(0.0, min(1.0, float(target_weight)))
    band = float(spec.rebalance_band_pct)
    lows, highs = spec.resolve_bounds([symbol])
    hard_min = float(lows[0])
    hard_max = float(highs[0])

    raw_min = max(0.0, target - band)
    raw_max = min(1.0, target + band)

    # Clamp to hard IPS bounds while preserving min_band <= target <= max_band invariants.
    min_band = min(target, max(hard_min, raw_min))
    max_band = max(target, min(hard_max, raw_max))
    return round(min_band, 6), round(max_band, 6)


class TradeOrder(BaseModel):
    """Single security rebalancing instruction relative to IPS target & corridor."""

    ticker: str
    current_value: float
    current_weight: float
    target_weight: float
    min_band: float
    max_band: float
    drift_pct: float
    breached_band: bool
    action: TradeAction
    trade_value: float
    estimated_tax_note: str = ""


class RebalancePlan(BaseModel):
    """Complete drift diagnostic and cash-neutral buy/sell trade blotter."""

    total_value: float
    max_drift_pct: float
    needs_rebalance: bool
    breached_tickers: list[str] = Field(default_factory=list)
    turnover_pct: float
    total_buys: float
    total_sells: float
    orders: list[TradeOrder]


def compute_drift_and_rebalance(
    holdings_values: dict[str, float],
    target_weights: dict[str, float],
    rebalance_band_pct: float = 0.05,
    custom_bands: dict[str, tuple[float, float]] | None = None,
    constraint_spec: ConstraintSpec | None = None,
    tax_bracket: float = 0.0,
    min_trade_dollars: float = 100.0,
) -> RebalancePlan:
    """Compare current dollar holdings against IPS target weights and emit concrete trades."""
    clean_holdings = {k.strip().upper(): max(float(v), 0.0) for k, v in holdings_values.items()}
    clean_targets = {k.strip().upper(): max(float(v), 0.0) for k, v in target_weights.items()}

    total_value = sum(clean_holdings.values())
    if total_value <= 0.0:
        raise ValueError("Total portfolio snapshot value must be positive to compute drift.")

    target_sum = sum(clean_targets.values())
    if target_sum <= 0.0:
        raise ValueError("Target weights must sum to a positive value.")
    # Normalize minor rounding drift in stored target weights so trades stay cash-neutral.
    norm_targets = {k: v / target_sum for k, v in clean_targets.items()}

    all_tickers = sorted(set(clean_holdings.keys()) | set(norm_targets.keys()))
    orders: list[TradeOrder] = []
    breached_tickers: list[str] = []
    max_abs_drift = 0.0

    for ticker in all_tickers:
        curr_val = clean_holdings.get(ticker, 0.0)
        curr_w = curr_val / total_value
        tgt_w = norm_targets.get(ticker, 0.0)

        if custom_bands and ticker in custom_bands:
            min_band, max_band = custom_bands[ticker]
            if constraint_spec is not None:
                hard_lo, hard_hi = constraint_spec.resolve_bounds([ticker])
                min_band = min(tgt_w, max(float(hard_lo[0]), min_band))
                max_band = max(tgt_w, min(float(hard_hi[0]), max_band))
        elif constraint_spec is not None:
            min_band, max_band = compute_clamped_corridor(ticker, tgt_w, constraint_spec)
        else:
            min_band = max(0.0, tgt_w - rebalance_band_pct)
            max_band = min(1.0, tgt_w + rebalance_band_pct)

        drift = curr_w - tgt_w
        max_abs_drift = max(max_abs_drift, abs(drift))
        breached = (curr_w < min_band - 1e-6) or (curr_w > max_band + 1e-6)
        if breached:
            breached_tickers.append(ticker)

        target_val = tgt_w * total_value
        delta_val = target_val - curr_val

        if abs(delta_val) < min_trade_dollars:
            action: TradeAction = "HOLD"
            trade_val = 0.0
            tax_note = "Below minimum trade threshold"
        elif delta_val > 0:
            action = "BUY"
            trade_val = round(delta_val, 2)
            tax_note = "No tax event (purchase)"
        else:
            action = "SELL"
            trade_val = round(abs(delta_val), 2)
            if tax_bracket >= 0.30:
                tax_note = f"Tax-sensitive sale ({tax_bracket:.0%} bracket — prefer LTCG lots)"
            elif tax_bracket > 0.0:
                tax_note = f"Realizes gains/losses ({tax_bracket:.0%} bracket)"
            else:
                tax_note = "Tax-exempt / deferred sale"

        orders.append(
            TradeOrder(
                ticker=ticker,
                current_value=round(curr_val, 2),
                current_weight=curr_w,
                target_weight=tgt_w,
                min_band=min_band,
                max_band=max_band,
                drift_pct=drift,
                breached_band=breached,
                action=action,
                trade_value=trade_val,
                estimated_tax_note=tax_note,
            )
        )

    # Sort breached orders first, then largest absolute trade size.
    orders.sort(key=lambda o: (not o.breached_band, -o.trade_value, o.ticker))

    total_buys = round(sum(o.trade_value for o in orders if o.action == "BUY"), 2)
    total_sells = round(sum(o.trade_value for o in orders if o.action == "SELL"), 2)
    # Standard one-way portfolio turnover = 0.5 * sum(|curr_w - tgt_w|).
    turnover = 0.5 * sum(abs(o.drift_pct) for o in orders)

    return RebalancePlan(
        total_value=round(total_value, 2),
        max_drift_pct=max_abs_drift,
        needs_rebalance=len(breached_tickers) > 0,
        breached_tickers=breached_tickers,
        turnover_pct=turnover,
        total_buys=total_buys,
        total_sells=total_sells,
        orders=orders,
    )
