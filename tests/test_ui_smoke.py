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
    dates = pd.bdate_range("2024-01-02", periods=600)
    tickers = ["AAPL", "MSFT", "NVDA", "TLT", "GLD", "VTI", "SPY", "IEF", "SHV", "QQQ", "VXUS", "VEA", "INDA", "EWG", "TIP", "HYG"]
    rets = rng.normal(0.0004, 0.011, size=(len(dates), len(tickers)))
    prices = pd.DataFrame(100.0 * np.cumprod(1.0 + rets, axis=0), index=dates, columns=tickers)
    return prices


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
