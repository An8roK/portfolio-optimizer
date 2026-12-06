"""Zero-look-ahead causal walk-forward replay engine for the 4-Spoke Signal Bus."""

from __future__ import annotations

import time
from datetime import date
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from core.engine.contracts import ConstraintSpec
from core.engine.metrics import TRADING_DAYS, compute_growth_and_drawdown, compute_metrics
from core.signals.contracts import (
    ALL_IPS_ASSET_CLASSES,
    CreditSpreadPoint,
    MacroRegionSignal,
    SignalBusSnapshot,
)
from core.solver.contracts import OptimizationRequest, SolverMethod
from core.solver.runner import solve_portfolio
from core.solver.views import build_policy_prior_weights

# Historical regime windows aligned with macro/credit inflection points in 2020-2026.
WALKFORWARD_REGIME_WINDOWS: tuple[tuple[str, str, str], ...] = (
    ("2021 Post-COVID", "2021-01-01", "2021-12-31"),
    ("2022 Rate-Hike Bear", "2022-01-01", "2022-10-12"),
    ("2023-2024 Expansion", "2022-10-13", "2024-12-31"),
    ("2025-2026 Spread Widening", "2025-01-01", "2027-12-31"),
)

_MIN_TRAILING_OBS = 126  # Require at least 6 months of trading history before first rebalance.


class WalkForwardConfig(BaseModel):
    """Configuration for a point-in-time causal walk-forward replay."""

    start_date: date
    end_date: date
    rebalance_freq: Literal["QE", "ME"] = "QE"
    solver_method: SolverMethod = SolverMethod.BL_MVO
    taa_tilt_budget_pct: float = Field(default=10.0, ge=0.0, le=30.0)
    slippage_bps: float = Field(default=10.0, ge=0.0, le=100.0)
    macro_pub_lag_days: int = Field(default=30, ge=0, le=90)
    trailing_vol_window_days: int = Field(default=252, ge=126, le=756)
    risk_free_rate: float = Field(default=0.0425, ge=0.0, le=0.25)


class WalkForwardRebalanceLog(BaseModel):
    """Immutable audit record for a single historical causal rebalance event."""

    rebalance_date: date
    macro_as_of_date: date | None = None
    spread_as_of_date: date | None = None
    us_macro_phase: str = "N/A"
    us_rec_prob_12m: float | None = None
    credit_spread_regime: str = "NEUTRAL"
    hy_oas_bps: float | None = None
    active_views_count: int = 0
    one_way_turnover: float = 0.0
    friction_bps: float = 0.0
    solver_status: str = "OPTIMAL"
    solve_time_ms: float = 0.0
    top_weights: dict[str, float] = Field(default_factory=dict)
    weights: dict[str, float] = Field(default_factory=dict)
    asset_class_weights: dict[str, float] = Field(default_factory=dict)


class WalkForwardResult(BaseModel):
    """Complete out-of-sample causal walk-forward replay output."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    config: WalkForwardConfig
    tickers: list[str]
    nav_df: pd.DataFrame
    weights_history_df: pd.DataFrame
    rebalance_logs: list[WalkForwardRebalanceLog] = Field(default_factory=list)
    regime_breakdown_df: pd.DataFrame
    summary_metrics: dict[str, Any] = Field(default_factory=dict)


def _normalize_prices(prices_df: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """Sort prices chronologically, strip tz info, and keep requested ticker columns."""
    if prices_df is None or prices_df.empty:
        return pd.DataFrame()
    df = prices_df.copy()
    df.index = pd.to_datetime(df.index).tz_localize(None)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    present = [t for t in dict.fromkeys(tickers) if t in df.columns]
    if not present:
        return pd.DataFrame()
    return df[present].apply(pd.to_numeric, errors="coerce")


def _prepare_macro_df(macro_history_df: pd.DataFrame | None) -> pd.DataFrame:
    """Standardize historical macro signal columns for fast strictly-causal slicing."""
    if macro_history_df is None or macro_history_df.empty:
        return pd.DataFrame()
    df = macro_history_df.copy()
    date_col = "date" if "date" in df.columns else "as_of_date"
    if date_col not in df.columns or "region_code" not in df.columns:
        return pd.DataFrame()
    df["date"] = pd.to_datetime(df[date_col]).dt.tz_localize(None)
    df["region_code"] = df["region_code"].astype(str).str.strip().str.upper()
    return df.sort_values(["date", "region_code"]).reset_index(drop=True)


def _prepare_spread_df(spread_history_df: pd.DataFrame | None) -> pd.DataFrame:
    """Standardize historical daily credit spread columns for fast strictly-causal slicing."""
    if spread_history_df is None or spread_history_df.empty:
        return pd.DataFrame()
    df = spread_history_df.copy()
    date_col = "trade_date" if "trade_date" in df.columns else "date"
    if date_col not in df.columns:
        return pd.DataFrame()
    df["trade_date"] = pd.to_datetime(df[date_col]).dt.tz_localize(None)
    if "spread_regime" in df.columns:
        df["spread_regime"] = (
            df["spread_regime"].fillna("NEUTRAL").astype(str).str.strip().str.upper()
        )
    else:
        df["spread_regime"] = "NEUTRAL"
    return df.sort_values("trade_date").reset_index(drop=True)


def _safe_float(val: object, default: float = 0.0) -> float:
    if val is None:
        return default
    try:
        f = float(val)
        return default if f != f else f
    except (TypeError, ValueError):
        return default


def _opt_float(val: object) -> float | None:
    if val is None:
        return None
    try:
        f = float(val)
        return None if f != f else f
    except (TypeError, ValueError):
        return None


def _build_pit_macro_signals(
    macro_df: pd.DataFrame,
    rebalance_ts: pd.Timestamp,
    pub_lag_days: int,
) -> tuple[list[MacroRegionSignal], date | None]:
    """Slice macro rows strictly <= (t - pub_lag_days) and take the latest row per region."""
    if macro_df.empty:
        return [], None
    cutoff = rebalance_ts - pd.Timedelta(days=int(pub_lag_days))
    eligible = macro_df.loc[macro_df["date"] <= cutoff]
    if eligible.empty:
        return [], None

    # Strictly causal: since eligible is sorted ascending by date, groupby.last() picks latest <= cutoff.
    latest_per_region = eligible.groupby("region_code", as_index=False).last()
    signals: list[MacroRegionSignal] = []
    max_dt: date | None = None

    for row in latest_per_region.to_dict(orient="records"):
        row_ts = pd.Timestamp(row["date"])
        row_dt = row_ts.date()
        if max_dt is None or row_dt > max_dt:
            max_dt = row_dt
        phase_raw = row.get("cycle_phase", row.get("phase_label", "Mid Expansion"))
        phase_str = (
            str(phase_raw).strip()
            if phase_raw is not None and not (isinstance(phase_raw, float) and phase_raw != phase_raw)
            else "Mid Expansion"
        )
        vel_raw = row.get("cycle_momentum", row.get("cycle_velocity", 0.0))
        rec_raw = row.get("recession_prob_12m", row.get("rec_prob_12m", 0.0))
        reg_name = row.get("region_name") or row["region_code"]
        bench_etf = row.get("benchmark_etf") or ""

        signals.append(
            MacroRegionSignal(
                as_of_date=row_dt,
                region_code=str(row["region_code"]),
                region_name=str(reg_name),
                benchmark_etf="" if isinstance(bench_etf, float) else str(bench_etf),
                cycle_level=_safe_float(row.get("cycle_level"), 0.0),
                cycle_velocity=_safe_float(vel_raw, 0.0),
                phase_angle_deg=_safe_float(row.get("phase_angle_deg"), 0.0),
                amplitude=_safe_float(row.get("amplitude"), 1.0),
                phase_label=phase_str,
                inflation_z=_safe_float(row.get("inflation_z"), 0.0),
                kalman_var=_safe_float(row.get("kalman_var"), 0.05),
                rec_prob_12m=_safe_float(rec_raw, 0.0),
            )
        )

    return signals, max_dt


def _build_pit_spread_signal(
    spread_df: pd.DataFrame,
    rebalance_ts: pd.Timestamp,
) -> tuple[list[CreditSpreadPoint], date | None]:
    """Slice credit spreads strictly <= t and return the single latest point-in-time observation."""
    if spread_df.empty:
        return [], None
    eligible = spread_df.loc[spread_df["trade_date"] <= rebalance_ts]
    if eligible.empty:
        return [], None

    last_row = eligible.iloc[-1]
    sp_dt = pd.Timestamp(last_row["trade_date"]).date()
    baa_val = last_row.get("moodys_baa_10y_bps", last_row.get("moodys_baa10y_bps"))
    point = CreditSpreadPoint(
        trade_date=sp_dt,
        hy_oas_bps=_opt_float(last_row.get("hy_oas_bps")),
        ig_oas_bps=_opt_float(last_row.get("ig_oas_bps")),
        hy_oas_z_3y=_opt_float(last_row.get("hy_oas_z_3y")),
        moodys_baa_10y_bps=_opt_float(baa_val),
        spread_regime=str(last_row.get("spread_regime") or "NEUTRAL"),
    )
    return [point], sp_dt


def _generate_causal_rebalance_dates(
    trading_index: pd.DatetimeIndex,
    start_date: date,
    end_date: date,
    freq: Literal["QE", "ME"],
) -> list[pd.Timestamp]:
    """Select rebalance dates using strictly non-anticipative first-trading-day-of-period rules.

    Deciding whether date t is a rebalance date uses ONLY t and the preceding date, so
    truncating or mutating data strictly after t can never alter the schedule at or before t.
    """
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    rebalance_dates: list[pd.Timestamp] = []
    last_period: tuple[int, int] | None = None

    for pos, dt in enumerate(trading_index):
        if dt < start_ts:
            continue
        if dt > end_ts:
            break
        # Require at least _MIN_TRAILING_OBS prior trading observations before first solve.
        if pos < _MIN_TRAILING_OBS:
            continue
        period_key = (dt.year, (dt.month - 1) // 3 + 1) if freq == "QE" else (dt.year, dt.month)
        if last_period is None or period_key != last_period:
            rebalance_dates.append(dt)
            last_period = period_key

    return rebalance_dates


def _aggregate_asset_class_weights(
    weights: dict[str, float],
    asset_metadata: dict[str, dict[str, Any]],
) -> dict[str, float]:
    """Roll ticker weights up to the 5 canonical IPS asset classes."""
    totals = {ac: 0.0 for ac in ALL_IPS_ASSET_CLASSES}
    for tkr, w in weights.items():
        ac = str(asset_metadata.get(tkr, {}).get("ips_asset_class", "Equities"))
        if ac not in totals:
            ac = "Equities"
        totals[ac] += float(w)
    return {k: round(v, 6) for k, v in totals.items()}


def _build_regime_breakdown(nav_df: pd.DataFrame) -> pd.DataFrame:
    """Compute Policy SAA, Causal Tactical, and SPY return/drawdown stats across historical regimes."""
    cols = [
        "Regime",
        "Window",
        "Days",
        "Policy SAA Return",
        "Causal Tactical Return",
        "SPY Return",
        "Active Alpha (bps)",
        "Tactical Max DD",
        "SPY Max DD",
    ]
    if nav_df.empty or len(nav_df) < 15:
        return pd.DataFrame(columns=cols)

    rets = nav_df.pct_change().dropna()
    rows: list[dict[str, Any]] = []
    for name, start_str, end_str in WALKFORWARD_REGIME_WINDOWS:
        sub = rets.loc[start_str:end_str]
        if len(sub) < 15:
            continue
        pol_g, _ = compute_growth_and_drawdown(sub["Policy SAA"], initial_capital=100.0)
        tac_g, tac_dd = compute_growth_and_drawdown(sub["Causal Tactical"], initial_capital=100.0)
        spy_g, spy_dd = compute_growth_and_drawdown(sub["SPY Benchmark"], initial_capital=100.0)

        pol_ret = float(pol_g.iloc[-1] / 100.0 - 1.0)
        tac_ret = float(tac_g.iloc[-1] / 100.0 - 1.0)
        spy_ret = float(spy_g.iloc[-1] / 100.0 - 1.0)

        rows.append(
            {
                "Regime": name,
                "Window": f"{sub.index.min().strftime('%Y-%m')} to {sub.index.max().strftime('%Y-%m')}",
                "Days": int(len(sub)),
                "Policy SAA Return": pol_ret,
                "Causal Tactical Return": tac_ret,
                "SPY Return": spy_ret,
                "Active Alpha (bps)": round((tac_ret - pol_ret) * 10_000.0, 1),
                "Tactical Max DD": float(tac_dd.min()),
                "SPY Max DD": float(spy_dd.min()),
            }
        )

    return pd.DataFrame(rows, columns=cols)


def _metrics_dict(nav_series: pd.Series, spy_rets: pd.Series, rf: float) -> dict[str, float]:
    """Summarize a $100 NAV curve into institutional risk/return metrics."""
    daily_r = nav_series.pct_change().dropna()
    if daily_r.empty:
        return {
            "cagr": 0.0,
            "volatility": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "max_drawdown": 0.0,
            "ending_nav": float(nav_series.iloc[-1]) if not nav_series.empty else 100.0,
        }
    m = compute_metrics(daily_r, spy_rets.reindex(daily_r.index).fillna(0.0), risk_free_rate=rf, initial_capital=100.0)
    return {
        "cagr": float(m.annualized_return),
        "volatility": float(m.annualized_volatility),
        "sharpe": float(m.sharpe_ratio),
        "sortino": float(m.sortino_ratio),
        "max_drawdown": float(m.max_drawdown),
        "ending_nav": float(nav_series.iloc[-1]),
    }


def run_causal_walkforward(
    tickers: list[str],
    asset_metadata: dict[str, dict[str, Any]],
    prices_df: pd.DataFrame,
    spy_series: pd.Series,
    macro_history_df: pd.DataFrame | None,
    spread_history_df: pd.DataFrame | None,
    spec: ConstraintSpec,
    config: WalkForwardConfig,
) -> WalkForwardResult:
    """Execute a strictly causal, zero-look-ahead historical walk-forward backtest.

    Operates on Core ETFs (excluding live-only single-stock equity factor snapshots to prevent
    survivorship and look-ahead bias). At every rebalance date t:
    - Price/return window is sliced strictly <= t.
    - Macro cycle signals are sliced strictly <= (t - macro_pub_lag_days).
    - Daily credit spreads are sliced strictly <= t.
    """
    t0_wall = time.perf_counter()

    # Keep only non-satellite Core ETFs to prevent survivorship/look-ahead bias from live-only stock snapshots.
    core_tickers = [
        t.strip().upper()
        for t in dict.fromkeys(tickers)
        if not bool(asset_metadata.get(t.strip().upper(), {}).get("is_satellite", False))
    ]
    clean_prices = _normalize_prices(prices_df, core_tickers)
    if clean_prices.empty or len(clean_prices) <= _MIN_TRAILING_OBS:
        raise ValueError(
            "Insufficient price history for causal walk-forward replay (need > 126 trading days)."
        )

    macro_df = _prepare_macro_df(macro_history_df)
    spread_df = _prepare_spread_df(spread_history_df)

    rebalance_dates = _generate_causal_rebalance_dates(
        clean_prices.index,
        start_date=config.start_date,
        end_date=config.end_date,
        freq=config.rebalance_freq,
    )
    if not rebalance_dates:
        raise ValueError(
            "No valid rebalance dates fall inside the requested replay window with >= 126 trailing trading days."
        )

    first_rebal = rebalance_dates[0]
    end_ts = min(pd.Timestamp(config.end_date), clean_prices.index[-1])
    replay_dates = clean_prices.loc[(clean_prices.index >= first_rebal) & (clean_prices.index <= end_ts)].index
    if len(replay_dates) < 2:
        raise ValueError("Replay window contains fewer than 2 trading days.")

    rebal_set = set(rebalance_dates)
    # Decouple ex-post backtest execution slippage (config.slippage_bps) from ex-ante IPS solver penalty
    # so execution-cost stress tests compare identical target weight trajectories monotonically.
    rebalance_spec = spec.model_copy(
        update={
            "taa_tilt_budget_pct": float(config.taa_tilt_budget_pct),
        }
    )

    # Pre-compute simple daily returns strictly day-over-day (day d return uses only price[d] / price[d-1] - 1).
    daily_returns_all = clean_prices.pct_change().fillna(0.0)

    policy_book: dict[str, float] = {}
    tactical_book: dict[str, float] = {}
    policy_nav_vals: list[float] = []
    tactical_nav_vals: list[float] = []
    nav_index: list[pd.Timestamp] = []

    rebalance_logs: list[WalkForwardRebalanceLog] = []
    weight_history_rows: list[dict[str, Any]] = []
    cum_friction_bps = 0.0
    tactical_turnovers: list[float] = []

    def _rebalance_at(dt: pd.Timestamp, is_initial: bool) -> None:
        nonlocal policy_book, tactical_book, cum_friction_bps

        # 1. Strictly causal price window: ONLY rows <= dt.
        price_slice = clean_prices.loc[clean_prices.index <= dt].tail(config.trailing_vol_window_days + 1)
        # Keep assets that are live at dt and have at least 60 valid observations strictly <= dt.
        valid_cols = [
            c
            for c in price_slice.columns
            if pd.notna(price_slice[c].iloc[-1]) and int(price_slice[c].notna().sum()) >= 60
        ]
        if len(valid_cols) < 2:
            valid_cols = [c for c in price_slice.columns if pd.notna(price_slice[c].iloc[-1])]

        ret_window = price_slice[valid_cols].pct_change().dropna(how="all").fillna(0.0)
        active_meta = {c: asset_metadata.get(c, {}) for c in valid_cols}

        # 2. Strictly causal macro (with publication lag) and credit spread snapshots.
        pit_macro, macro_dt = _build_pit_macro_signals(macro_df, dt, config.macro_pub_lag_days)
        pit_spreads, spread_dt = _build_pit_spread_signal(spread_df, dt)
        pit_snapshot = SignalBusSnapshot(
            macro_regions=pit_macro,
            etfs=[],
            equities=[],
            credit_issuers=[],
            credit_spreads=pit_spreads,
            source_mode="LIVE" if (pit_macro or pit_spreads) else "OFFLINE",
        )

        # 3. Compute drifted weights prior to rebalance (None on inception).
        if is_initial:
            drifted_pol_w: dict[str, float] | None = None
            drifted_tac_w: dict[str, float] | None = None
            pol_total = 100.0
            tac_total = 100.0
        else:
            pol_total = max(sum(policy_book.values()), 1e-9)
            tac_total = max(sum(tactical_book.values()), 1e-9)
            drifted_pol_w = {k: v / pol_total for k, v in policy_book.items() if v > 0.0}
            drifted_tac_w = {k: v / tac_total for k, v in tactical_book.items() if v > 0.0}

        # 4. Solve Policy SAA prior and Causal Tactical target weights.
        policy_w = build_policy_prior_weights(valid_cols, active_meta, rebalance_spec)
        req = OptimizationRequest(
            tickers=valid_cols,
            asset_metadata=active_meta,
            returns_df=ret_window,
            risk_free_rate=config.risk_free_rate,
            spec=rebalance_spec,
            method=config.solver_method,
            signal_snapshot=pit_snapshot,
            current_weights=drifted_tac_w,
            policy_prior_weights=policy_w,
        )
        res = solve_portfolio(req)
        tactical_w = res.weights

        # 5. Apply one-way turnover slippage on rebalances after initial funding.
        if is_initial:
            tac_turn = 0.0
            pol_turn = 0.0
            tac_fric_bps = 0.0
            pol_after = pol_total
            tac_after = tac_total
        else:
            all_k_tac = set((drifted_tac_w or {}).keys()) | set(tactical_w.keys())
            tac_turn = 0.5 * sum(abs(tactical_w.get(k, 0.0) - (drifted_tac_w or {}).get(k, 0.0)) for k in all_k_tac)
            tac_fric_bps = tac_turn * float(config.slippage_bps)
            tac_after = tac_total * max(1.0 - tac_fric_bps / 10_000.0, 0.0)

            all_k_pol = set((drifted_pol_w or {}).keys()) | set(policy_w.keys())
            pol_turn = 0.5 * sum(abs(policy_w.get(k, 0.0) - (drifted_pol_w or {}).get(k, 0.0)) for k in all_k_pol)
            pol_after = pol_total * max(1.0 - (pol_turn * float(config.slippage_bps)) / 10_000.0, 0.0)

            cum_friction_bps += tac_fric_bps
            tactical_turnovers.append(tac_turn)

        policy_book = {k: pol_after * w for k, w in policy_w.items() if w > 1e-9}
        tactical_book = {k: tac_after * w for k, w in tactical_w.items() if w > 1e-9}

        # 6. Record glass-box rebalance audit entry.
        us_sig = next((r for r in pit_macro if r.region_code == "USA"), None)
        latest_sp = pit_spreads[-1] if pit_spreads else None
        views_count = len(res.bl_diagnostics.views) if res.bl_diagnostics is not None else 0
        ac_weights = _aggregate_asset_class_weights(tactical_w, active_meta)
        top_w = dict(sorted(tactical_w.items(), key=lambda kv: kv[1], reverse=True)[:5])

        rebalance_logs.append(
            WalkForwardRebalanceLog(
                rebalance_date=dt.date(),
                macro_as_of_date=macro_dt,
                spread_as_of_date=spread_dt,
                us_macro_phase=us_sig.phase_label if us_sig is not None else "N/A",
                us_rec_prob_12m=us_sig.rec_prob_12m if us_sig is not None else None,
                credit_spread_regime=latest_sp.spread_regime if latest_sp is not None else "NEUTRAL",
                hy_oas_bps=latest_sp.hy_oas_bps if latest_sp is not None else None,
                active_views_count=views_count,
                one_way_turnover=round(tac_turn, 6),
                friction_bps=round(tac_fric_bps, 2),
                solver_status=res.solver_status,
                solve_time_ms=round(res.solve_time_ms, 2),
                top_weights={k: round(v, 4) for k, v in top_w.items()},
                weights={k: round(v, 6) for k, v in tactical_w.items()},
                asset_class_weights=ac_weights,
            )
        )
        weight_history_rows.append({"date": dt, **ac_weights})

    # Step chronologically across every trading day in the replay window.
    for day_idx, dt in enumerate(replay_dates):
        if day_idx == 0:
            _rebalance_at(dt, is_initial=True)
        else:
            day_rets = daily_returns_all.loc[dt]
            policy_book = {
                k: v * (1.0 + float(day_rets.get(k, 0.0))) for k, v in policy_book.items()
            }
            tactical_book = {
                k: v * (1.0 + float(day_rets.get(k, 0.0))) for k, v in tactical_book.items()
            }
            if dt in rebal_set:
                _rebalance_at(dt, is_initial=False)

        nav_index.append(dt)
        policy_nav_vals.append(float(sum(policy_book.values())))
        tactical_nav_vals.append(float(sum(tactical_book.values())))

    # Align SPY benchmark onto exact replay dates and normalize to $100 start.
    spy_clean = spy_series.copy()
    spy_clean.index = pd.to_datetime(spy_clean.index).tz_localize(None)
    spy_clean = spy_clean.sort_index()
    spy_aligned = spy_clean.reindex(nav_index).ffill().bfill()
    if spy_aligned.empty or float(spy_aligned.iloc[0]) <= 0.0:
        spy_nav = pd.Series(100.0, index=nav_index)
    else:
        spy_nav = 100.0 * (spy_aligned / float(spy_aligned.iloc[0]))

    nav_df = pd.DataFrame(
        {
            "Policy SAA": policy_nav_vals,
            "Causal Tactical": tactical_nav_vals,
            "SPY Benchmark": spy_nav.to_numpy(dtype=float),
        },
        index=pd.DatetimeIndex(nav_index, name="Date"),
    )

    weights_history_df = (
        pd.DataFrame(weight_history_rows).set_index("date")
        if weight_history_rows
        else pd.DataFrame(columns=list(ALL_IPS_ASSET_CLASSES))
    )
    regime_breakdown_df = _build_regime_breakdown(nav_df)

    spy_rets = nav_df["SPY Benchmark"].pct_change().dropna()
    pol_metrics = _metrics_dict(nav_df["Policy SAA"], spy_rets, config.risk_free_rate)
    tac_metrics = _metrics_dict(nav_df["Causal Tactical"], spy_rets, config.risk_free_rate)
    spy_metrics = _metrics_dict(nav_df["SPY Benchmark"], spy_rets, config.risk_free_rate)

    runtime_ms = (time.perf_counter() - t0_wall) * 1000.0
    avg_turnover = float(np.mean(tactical_turnovers)) if tactical_turnovers else 0.0

    summary_metrics = {
        "policy_saa": pol_metrics,
        "tactical_bl": tac_metrics,
        "spy": spy_metrics,
        "active_alpha_cagr_bps": round((tac_metrics["cagr"] - pol_metrics["cagr"]) * 10_000.0, 1),
        "active_alpha_cum_bps": round(
            ((tac_metrics["ending_nav"] - pol_metrics["ending_nav"]) / 100.0) * 10_000.0, 1
        ),
        "max_dd_reduction_vs_spy_pct": round(
            (tac_metrics["max_drawdown"] - spy_metrics["max_drawdown"]) * 100.0, 2
        ),
        "avg_one_way_turnover": round(avg_turnover, 4),
        "cum_friction_bps": round(cum_friction_bps, 2),
        "rebalance_count": len(rebalance_logs),
        "runtime_ms": round(runtime_ms, 1),
        "start_date_actual": nav_df.index[0].strftime("%Y-%m-%d"),
        "end_date_actual": nav_df.index[-1].strftime("%Y-%m-%d"),
        "note": (
            f"Point-in-Time Core ETF Causal Replay ({len(clean_prices.columns)} Core ETFs; "
            f"{config.macro_pub_lag_days}-day macro publication lag; single-stock equity factors "
            "excluded from historical replay because equity fundamental snapshots are live-only)."
        ),
    }

    return WalkForwardResult(
        config=config,
        tickers=list(clean_prices.columns),
        nav_df=nav_df,
        weights_history_df=weights_history_df,
        rebalance_logs=rebalance_logs,
        regime_breakdown_df=regime_breakdown_df,
        summary_metrics=summary_metrics,
    )
