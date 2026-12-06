"""Streamlit AppTest smoke suite verifying all 3 pages render cleanly with zero uncaught exceptions."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from core.engine.data import slice_price_bundle
from tests.test_signals_and_funnel import _build_synthetic_snapshot

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_market_data():
    rng = np.random.default_rng(17)
    dates = pd.bdate_range("2020-01-02", periods=1600)
    tickers = ["AAPL", "MSFT", "NVDA", "TLT", "GLD", "VTI", "SPY", "IEF", "SHV", "QQQ", "VXUS", "VEA", "INDA", "EWG", "TIP", "HYG", "LQD", "PDBC", "VNQ"]
    rets = rng.normal(0.00035, 0.011, size=(len(dates), len(tickers)))
    prices = pd.DataFrame(100.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=tickers)
    return prices


def _synthetic_macro_history() -> pd.DataFrame:
    dates = pd.date_range("2019-01-01", "2026-06-01", freq="MS")
    rows = []
    for dt in dates:
        for code, name, etf in (("USA", "United States", "SPY"), ("GLOBAL_SYNC", "Global Sync", "ACWI"), ("G4E", "Eurozone", "EZU"), ("IND", "India", "INDA")):
            rows.append(
                {
                    "region_code": code,
                    "region_name": name,
                    "date": dt,
                    "cycle_phase": "Mid Expansion" if dt.year != 2022 else "Early Slowdown",
                    "cycle_level": 0.4 if dt.year != 2022 else -0.6,
                    "cycle_momentum": 0.25 if dt.year != 2022 else -0.45,
                    "phase_angle_deg": 45.0,
                    "amplitude": 1.1,
                    "inflation_z": 0.5,
                    "kalman_var": 0.04,
                    "recession_prob_12m": 0.12 if dt.year != 2022 else 0.42,
                    "benchmark_etf": etf,
                }
            )
    return pd.DataFrame(rows)


def _synthetic_spread_history() -> pd.DataFrame:
    dates = pd.bdate_range("2019-01-02", "2026-06-01")
    return pd.DataFrame(
        {
            "trade_date": dates,
            "hy_oas_bps": [510.0 if d.year == 2022 else 340.0 for d in dates],
            "ig_oas_bps": [150.0 if d.year == 2022 else 105.0 for d in dates],
            "hy_oas_z_3y": [1.1 if d.year == 2022 else -0.2 for d in dates],
            "spread_regime": ["WIDENING" if d.year == 2022 else "NEUTRAL" for d in dates],
            "moodys_baa10y_bps": [230.0 for _ in dates],
        }
    )


def test_all_four_pages_render_without_exceptions(monkeypatch) -> None:
    snap = _build_synthetic_snapshot()
    prices = _synthetic_market_data()

    def _fake_load_snapshot():
        return snap

    def _fake_fetch_price_history(tickers: tuple[str, ...], max_years: int = 10) -> pd.DataFrame:
        cols = list(dict.fromkeys([*tickers, "SPY"]))
        df = pd.DataFrame(index=prices.index)
        for i, col in enumerate(cols):
            df[col] = prices[col] if col in prices.columns else prices["VTI"] * (1.0 + 0.01 * i)
        return df

    def _fake_load_market_with_sources(tickers: tuple[str, ...], lookback_years: int):
        df = _fake_fetch_price_history(tickers, max_years=10)
        bundle = slice_price_bundle(df, tickers, lookback_years)
        sources = {t: "bigquery" if t in {"VTI", "TLT", "GLD", "SPY"} else "yfinance" for t in tickers}
        return bundle, df, sources

    def _fake_load_market(tickers: tuple[str, ...], lookback_years: int):
        bundle, df, _ = _fake_load_market_with_sources(tickers, lookback_years)
        return bundle, df

    monkeypatch.setattr("ui.cache.load_signal_bus_snapshot", _fake_load_snapshot)
    monkeypatch.setattr("ui.cache.fetch_price_history", _fake_fetch_price_history)
    monkeypatch.setattr("ui.cache.load_market_data", _fake_load_market)
    monkeypatch.setattr("ui.cache.load_market_data_with_sources", _fake_load_market_with_sources)
    monkeypatch.setattr("ui.cache.load_macro_history", lambda start_date="2019-01-01": _synthetic_macro_history())
    monkeypatch.setattr("ui.cache.load_credit_spread_history", lambda start_date="2019-01-01": _synthetic_spread_history())

    # Ensure IPS Studio works cleanly even when local PostgreSQL is not running
    def _raise_db_unavailable(*args, **kwargs):
        from db.session import DatabaseConfigError

        raise DatabaseConfigError("Offline test environment")

    monkeypatch.setattr("db.session.get_session", _raise_db_unavailable)

    # 1. Stage 1: IPS Studio
    at_ips = AppTest.from_file(str(ROOT / "pages" / "ips_workbench.py"), default_timeout=20)
    at_ips.run()
    assert not at_ips.exception, f"IPS Studio raised exception: {at_ips.exception}"

    # 2. Stage 2: Signal Bus Intelligence
    at_sig = AppTest.from_file(str(ROOT / "pages" / "signal_bus.py"), default_timeout=20)
    at_sig.run()
    assert not at_sig.exception, f"Signal Bus page raised exception: {at_sig.exception}"

    # 3. Stage 3: Quant Optimizer — Standalone Sandbox Mode
    at_opt_free = AppTest.from_file(str(ROOT / "pages" / "quant_sandbox.py"), default_timeout=25)
    at_opt_free.run()
    assert not at_opt_free.exception, f"Quant Optimizer (Standalone) raised exception: {at_opt_free.exception}"

    # 4. Stage 3: Quant Optimizer — Mandate Mode (preset context)
    at_opt_mandate = AppTest.from_file(str(ROOT / "pages" / "quant_sandbox.py"), default_timeout=25)
    at_opt_mandate.session_state["stage3_operating_mode"] = "Mandate Mode"
    at_opt_mandate.run()
    assert not at_opt_mandate.exception, f"Quant Optimizer (Mandate) raised exception: {at_opt_mandate.exception}"

    # 5. Stage 4: Decision Ledger & 3-Curve Shadow NAV
    at_ledger = AppTest.from_file(str(ROOT / "pages" / "decision_ledger.py"), default_timeout=25)
    at_ledger.run()
    assert not at_ledger.exception, f"Decision Ledger raised exception: {at_ledger.exception}"
