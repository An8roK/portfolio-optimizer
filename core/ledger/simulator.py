"""Pure-Python 3-Curve Mark-to-Market Shadow NAV engine and paper trade generator."""

from __future__ import annotations

from datetime import date
from typing import Any, Sequence

import numpy as np
import pandas as pd

from core.ledger.contracts import PaperTradeSpec, ShadowNavMetrics, TradeAction

OVERRIDE_THRESHOLD_L1 = 0.005  # 0.50% one-way L1 departure from Pure System triggers override governance.


def _normalize_weights(weights: dict[str, float]) -> dict[str, float]:
    clean = {str(k).strip().upper(): max(float(v), 0.0) for k, v in weights.items() if float(v) > 1e-9}
    total = sum(clean.values())
    if total <= 1e-12:
        return {}
    return {k: v / total for k, v in clean.items()}


def compute_override_l1_delta(
    system_weights: dict[str, float],
    approved_weights: dict[str, float],
) -> float:
    """Compute one-way L1 active override distance: 0.5 * sum(|w_approved - w_system|)."""
    sys_clean = {str(k).strip().upper(): float(v) for k, v in system_weights.items()}
    app_clean = {str(k).strip().upper(): float(v) for k, v in approved_weights.items()}
    all_tickers = set(sys_clean) | set(app_clean)
    return float(0.5 * sum(abs(app_clean.get(t, 0.0) - sys_clean.get(t, 0.0)) for t in all_tickers))


def generate_paper_trades(
    prior_weights: dict[str, float],
    approved_weights: dict[str, float],
    portfolio_value_usd: float,
    slippage_bps: float = 10.0,
    no_trade_buffer_pct: float = 0.5,
    latest_prices: dict[str, float] | None = None,
    trade_date: date | None = None,
) -> list[PaperTradeSpec]:
    """Generate cash-neutral BUY / SELL / HOLD paper execution fills respecting no-trade buffers."""
    prior = {str(k).strip().upper(): max(float(v), 0.0) for k, v in prior_weights.items()}
    target = {str(k).strip().upper(): max(float(v), 0.0) for k, v in approved_weights.items()}
    prices = {str(k).strip().upper(): float(v) for k, v in (latest_prices or {}).items() if v is not None and float(v) > 0}
    buf = max(float(no_trade_buffer_pct), 0.0) / 100.0
    slip = max(float(slippage_bps), 0.0)
    t_date = trade_date or date.today()

    trades: list[PaperTradeSpec] = []
    for ticker in sorted(set(prior) | set(target)):
        w_prev = prior.get(ticker, 0.0)
        w_tgt = target.get(ticker, 0.0)
        delta = w_tgt - w_prev
        if abs(delta) < buf:
            action: TradeAction = "HOLD"
            notional = 0.0
            cost_bps = 0.0
        elif delta > 0:
            action = "BUY"
            notional = round(delta * portfolio_value_usd, 2)
            cost_bps = round(abs(delta) * slip, 4)
        else:
            action = "SELL"
            notional = round(abs(delta) * portfolio_value_usd, 2)
            cost_bps = round(abs(delta) * slip, 4)

        trades.append(
            PaperTradeSpec(
                trade_date=t_date,
                ticker=ticker,
                action=action,
                prior_weight=round(w_prev, 6),
                target_weight=round(w_tgt, 6),
                delta_weight=round(delta, 6),
                notional_usd=notional,
                exec_price=round(prices[ticker], 4) if ticker in prices else None,
                est_slippage_bps=cost_bps,
            )
        )

    trades.sort(key=lambda tr: (-tr.notional_usd, tr.ticker))
    return trades


def _extract_decision_dict(item: Any) -> dict[str, Any]:
    """Accept either an ORM DecisionRecord or a plain dict for UI-free simulation."""
    if isinstance(item, dict):
        return {
            "id": str(item.get("id", "")),
            "decision_date": item["decision_date"],
            "policy_saa": _normalize_weights(item.get("policy_saa_weights_json") or item.get("policy_saa_weights") or {}),
            "pure_system": _normalize_weights(item.get("system_optimal_weights_json") or item.get("system_optimal_weights") or {}),
            "discretionary": _normalize_weights(item.get("approved_weights_json") or item.get("approved_weights") or {}),
            "override_flag": bool(item.get("override_flag", False)),
            "slippage_bps": item.get("slippage_bps"),
        }
    return {
        "id": str(item.id),
        "decision_date": item.decision_date,
        "policy_saa": _normalize_weights(item.policy_saa_weights_json),
        "pure_system": _normalize_weights(item.system_optimal_weights_json),
        "discretionary": _normalize_weights(item.approved_weights_json),
        "override_flag": bool(item.override_flag),
        "slippage_bps": None,
    }


def _max_drawdown_pct(nav_series: np.ndarray) -> float:
    if len(nav_series) < 2:
        return 0.0
    running_peak = np.maximum.accumulate(nav_series)
    dd = nav_series / np.maximum(running_peak, 1e-12) - 1.0
    return float(np.min(dd))


def _apply_rebalance(
    current_holdings: dict[str, float],
    target_weights: dict[str, float],
    slippage_bps: float,
    is_inception: bool,
    inception_reference_weights: dict[str, float] | None = None,
) -> tuple[dict[str, float], float]:
    """Rebalance dollar holdings to target weights, returning (new_holdings, friction_bps_applied)."""
    nav = sum(current_holdings.values())
    if nav <= 1e-12:
        return {}, 0.0

    if is_inception:
        # On inception, measure active-departure turnover vs. Policy SAA so zero-override stays exact.
        ref = inception_reference_weights if inception_reference_weights is not None else target_weights
        turnover = compute_override_l1_delta(ref, target_weights)
    else:
        drifted_w = {k: v / nav for k, v in current_holdings.items()}
        turnover = compute_override_l1_delta(drifted_w, target_weights)

    # One-way turnover * slippage_bps (in portfolio bps) applied directly as a NAV drag.
    friction_bps = float(turnover * max(slippage_bps, 0.0))
    nav_after_cost = nav * max(1.0 - friction_bps / 10_000.0, 0.0)
    new_holdings = {t: nav_after_cost * w for t, w in target_weights.items() if w > 1e-9}
    return new_holdings, friction_bps


def simulate_three_curve_shadow_nav(
    decisions: Sequence[Any],
    price_history_df: pd.DataFrame,
    spy_series: pd.Series,
    initial_nav: float = 100.0,
    slippage_bps: float = 10.0,
) -> tuple[pd.DataFrame, ShadowNavMetrics]:
    """Simulate daily drifting 3-curve Shadow NAV (Policy SAA, Pure System, Discretionary) + SPY.

    Rebalances all 3 parallel portfolios on each chronological decision_date with realistic
    turnover friction, returning the daily NAV DataFrame and exact alpha attribution metrics:
        total_active_alpha_bps == system_signal_alpha_bps + human_override_alpha_bps.
    """
    parsed = [_extract_decision_dict(d) for d in decisions]
    if not parsed or price_history_df.empty:
        return pd.DataFrame(), ShadowNavMetrics(decision_count=len(parsed))

    parsed.sort(key=lambda d: (d["decision_date"], d["id"]))
    override_count = sum(1 for d in parsed if d["override_flag"])

    # Clean price table: forward-fill isolated holiday gaps before computing daily simple returns.
    px = price_history_df.copy()
    px.index = pd.to_datetime(px.index).tz_localize(None)
    px = px.sort_index()
    px = px.ffill().bfill()
    rets_df = px.pct_change().fillna(0.0)

    spy = spy_series.copy()
    spy.index = pd.to_datetime(spy.index).tz_localize(None)
    spy = spy.sort_index().reindex(px.index).ffill().bfill()
    spy_rets = spy.pct_change().fillna(0.0)

    earliest_ts = pd.Timestamp(parsed[0]["decision_date"])
    active_dates = rets_df.index[rets_df.index >= earliest_ts]
    if len(active_dates) == 0:
        # Fallback to latest available trading date if decision_date is ahead of latest market close.
        active_dates = rets_df.index[-1:]

    # Map each decision to the first trading date >= decision_date (latest wins if same day).
    schedule: dict[pd.Timestamp, dict[str, Any]] = {}
    for dec in parsed:
        dec_ts = pd.Timestamp(dec["decision_date"])
        eligible_idx = active_dates[active_dates >= dec_ts]
        exec_ts = eligible_idx[0] if len(eligible_idx) > 0 else active_dates[-1]
        schedule[exec_ts] = dec

    pol_book: dict[str, float] = {}
    sys_book: dict[str, float] = {}
    disc_book: dict[str, float] = {}
    spy_nav = float(initial_nav)
    cum_sys_fric = 0.0
    cum_disc_fric = 0.0
    active_dec_id: str | None = None
    initialized = False

    rows: list[dict[str, Any]] = []

    for dt in active_dates:
        day_rets = rets_df.loc[dt]
        s_ret = float(spy_rets.loc[dt])

        if initialized:
            # 1. Mark all 3 drifting books to market using today's realized asset returns.
            pol_book = {t: val * (1.0 + float(day_rets.get(t, 0.0))) for t, val in pol_book.items()}
            sys_book = {t: val * (1.0 + float(day_rets.get(t, 0.0))) for t, val in sys_book.items()}
            disc_book = {t: val * (1.0 + float(day_rets.get(t, 0.0))) for t, val in disc_book.items()}
            spy_nav *= 1.0 + s_ret

        # 2. Apply scheduled decision checkpoint rebalance (if any on this date).
        if dt in schedule:
            dec = schedule[dt]
            active_dec_id = dec["id"]
            dec_slip = float(dec["slippage_bps"]) if dec["slippage_bps"] is not None else float(slippage_bps)

            if not initialized:
                pol_book = {t: float(initial_nav) * w for t, w in dec["policy_saa"].items()}
                sys_book = {"__CASH__": float(initial_nav)}
                disc_book = {"__CASH__": float(initial_nav)}
                sys_book, f_sys = _apply_rebalance(
                    sys_book,
                    dec["pure_system"],
                    slippage_bps=dec_slip,
                    is_inception=True,
                    inception_reference_weights=dec["policy_saa"],
                )
                disc_book, f_disc = _apply_rebalance(
                    disc_book,
                    dec["discretionary"],
                    slippage_bps=dec_slip,
                    is_inception=True,
                    inception_reference_weights=dec["policy_saa"],
                )
                cum_sys_fric += f_sys
                cum_disc_fric += f_disc
                initialized = True
            else:
                pol_book, _ = _apply_rebalance(
                    pol_book,
                    dec["policy_saa"],
                    slippage_bps=0.0,  # Policy benchmark is friction-free strategic baseline
                    is_inception=False,
                )
                sys_book, f_sys = _apply_rebalance(
                    sys_book,
                    dec["pure_system"],
                    slippage_bps=dec_slip,
                    is_inception=False,
                )
                disc_book, f_disc = _apply_rebalance(
                    disc_book,
                    dec["discretionary"],
                    slippage_bps=dec_slip,
                    is_inception=False,
                )
                cum_sys_fric += f_sys
                cum_disc_fric += f_disc

        if not initialized:
            continue

        pol_nav = float(sum(pol_book.values()))
        sys_nav = float(sum(sys_book.values()))
        disc_nav = float(sum(disc_book.values()))
        rows.append(
            {
                "nav_date": dt.date(),
                "policy_saa_nav": round(pol_nav, 6),
                "pure_system_nav": round(sys_nav, 6),
                "discretionary_nav": round(disc_nav, 6),
                "benchmark_spy_nav": round(spy_nav, 6),
                "active_decision_id": active_dec_id,
                "cum_system_friction_bps": round(cum_sys_fric, 4),
                "cum_discretionary_friction_bps": round(cum_disc_fric, 4),
            }
        )

    nav_df = pd.DataFrame(rows)
    if nav_df.empty:
        return nav_df, ShadowNavMetrics(decision_count=len(parsed), override_count=override_count)

    pol_arr = nav_df["policy_saa_nav"].to_numpy(dtype=float)
    sys_arr = nav_df["pure_system_nav"].to_numpy(dtype=float)
    disc_arr = nav_df["discretionary_nav"].to_numpy(dtype=float)
    spy_arr = nav_df["benchmark_spy_nav"].to_numpy(dtype=float)

    pol_ret = float(pol_arr[-1] / initial_nav - 1.0)
    sys_ret = float(sys_arr[-1] / initial_nav - 1.0)
    disc_ret = float(disc_arr[-1] / initial_nav - 1.0)
    spy_ret = float(spy_arr[-1] / initial_nav - 1.0)

    # Exact additive alpha decomposition (in basis points): Total Active = Signal + Human Override.
    sys_alpha_bps = (sys_ret - pol_ret) * 10_000.0
    human_alpha_bps = (disc_ret - sys_ret) * 10_000.0
    total_alpha_bps = sys_alpha_bps + human_alpha_bps

    metrics = ShadowNavMetrics(
        start_date=nav_df["nav_date"].iloc[0],
        end_date=nav_df["nav_date"].iloc[-1],
        trading_days=len(nav_df),
        policy_saa_return_pct=pol_ret,
        pure_system_return_pct=sys_ret,
        discretionary_return_pct=disc_ret,
        spy_return_pct=spy_ret,
        system_signal_alpha_bps=round(sys_alpha_bps, 2),
        human_override_alpha_bps=round(human_alpha_bps, 2),
        total_active_alpha_bps=round(total_alpha_bps, 2),
        policy_max_dd_pct=_max_drawdown_pct(pol_arr),
        system_max_dd_pct=_max_drawdown_pct(sys_arr),
        discretionary_max_dd_pct=_max_drawdown_pct(disc_arr),
        spy_max_dd_pct=_max_drawdown_pct(spy_arr),
        cum_system_friction_bps=round(cum_sys_fric, 2),
        cum_discretionary_friction_bps=round(cum_disc_fric, 2),
        override_count=override_count,
        decision_count=len(parsed),
    )
    return nav_df, metrics
