"""Unit tests for the IPS corridor drift detector and rebalancing trade generator."""

from __future__ import annotations

import pytest

from core.engine.contracts import ConstraintSpec
from core.ips.rebalancer import compute_clamped_corridor, compute_drift_and_rebalance


def test_corridors_clamp_strictly_to_constraint_spec_hard_bounds() -> None:
    spec = ConstraintSpec(
        tickers=["VTI", "BND", "SGOV", "NVDA"],
        default_min_weight=0.02,
        default_max_weight=0.35,
        max_weights={"NVDA": 0.15},
        rebalance_band_pct=0.06,
    )
    targets = {"VTI": 0.33, "BND": 0.30, "SGOV": 0.24, "NVDA": 0.13}
    holdings = {"VTI": 300_000.0, "BND": 250_000.0, "SGOV": 200_000.0, "NVDA": 250_000.0}

    nvda_min, nvda_max = compute_clamped_corridor("NVDA", 0.13, spec)
    assert nvda_min == pytest.approx(0.07)
    # 0.13 + 0.06 = 0.19 must be clamped to NVDA's hard 0.15 ConstraintSpec cap
    assert nvda_max == pytest.approx(0.15)

    plan = compute_drift_and_rebalance(
        holdings_values=holdings,
        target_weights=targets,
        rebalance_band_pct=spec.rebalance_band_pct,
        constraint_spec=spec,
    )
    lows, highs = spec.resolve_bounds(list(targets.keys()))
    bounds_map = dict(zip(targets.keys(), zip(lows, highs)))

    for order in plan.orders:
        hard_min, hard_max = bounds_map[order.ticker]
        assert order.max_band <= hard_max + 1e-9, f"{order.ticker} max_band exceeded cap"
        assert order.min_band >= hard_min - 1e-9, f"{order.ticker} min_band fell below floor"
        assert order.min_band <= order.target_weight <= order.max_band


def test_rebalancer_detects_corridor_breach_and_emits_cash_neutral_trades() -> None:
    holdings = {
        "VTI": 300_000.0,   # 30% vs 40% target (-10% breach)
        "BND": 200_000.0,   # 20% vs 40% target (-20% breach)
        "NVDA": 500_000.0,  # 50% vs 20% target (+30% breach)
    }
    targets = {"VTI": 0.40, "BND": 0.40, "NVDA": 0.20}

    plan = compute_drift_and_rebalance(
        holdings_values=holdings,
        target_weights=targets,
        rebalance_band_pct=0.05,
        tax_bracket=0.37,
    )

    assert plan.total_value == pytest.approx(1_000_000.0)
    assert plan.needs_rebalance is True
    assert set(plan.breached_tickers) == {"VTI", "BND", "NVDA"}
    assert plan.max_drift_pct == pytest.approx(0.30)
    assert plan.turnover_pct == pytest.approx(0.30)
    # Cash-neutral rebalancing: total buys equal total sells
    assert plan.total_buys == pytest.approx(plan.total_sells)
    assert plan.total_sells == pytest.approx(300_000.0)

    orders_by_ticker = {o.ticker: o for o in plan.orders}
    assert orders_by_ticker["NVDA"].action == "SELL"
    assert orders_by_ticker["NVDA"].trade_value == pytest.approx(300_000.0)
    assert "Tax-sensitive" in orders_by_ticker["NVDA"].estimated_tax_note
    assert orders_by_ticker["VTI"].action == "BUY"
    assert orders_by_ticker["BND"].action == "BUY"


def test_rebalancer_within_corridor_marks_no_breach() -> None:
    holdings = {"VTI": 510_000.0, "BND": 490_000.0}
    targets = {"VTI": 0.50, "BND": 0.50}

    plan = compute_drift_and_rebalance(
        holdings_values=holdings,
        target_weights=targets,
        rebalance_band_pct=0.05,
    )

    assert plan.needs_rebalance is False
    assert plan.breached_tickers == []
    assert plan.max_drift_pct == pytest.approx(0.01)


def test_rebalancer_handles_custom_bands_and_untargeted_legacy_holding() -> None:
    holdings = {"VTI": 600_000.0, "BND": 300_000.0, "XOM": 100_000.0}
    targets = {"VTI": 0.60, "BND": 0.40}  # XOM excluded -> 0% target

    plan = compute_drift_and_rebalance(
        holdings_values=holdings,
        target_weights=targets,
        rebalance_band_pct=0.05,
    )

    by_t = {o.ticker: o for o in plan.orders}
    assert by_t["XOM"].action == "SELL"
    assert by_t["XOM"].trade_value == pytest.approx(100_000.0)
    assert by_t["XOM"].breached_band is True
    assert by_t["BND"].action == "BUY"
    assert by_t["BND"].trade_value == pytest.approx(100_000.0)
    assert by_t["VTI"].action == "HOLD"


def test_rebalancer_rejects_zero_portfolio_value() -> None:
    with pytest.raises(ValueError, match="positive"):
        compute_drift_and_rebalance({"VTI": 0.0}, {"VTI": 1.0})
