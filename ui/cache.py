"""Streamlit RAM caching wrappers around pure stateless core.engine and core.signals functions."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.engine.data import (
    MAX_LOOKBACK_YEARS,
    PriceBundle,
    fetch_price_history_with_source,
    slice_price_bundle,
)
from core.signals.client import BigQuerySignalBusClient
from core.signals.contracts import SignalBusSnapshot


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_price_history_cached(
    tickers: tuple[str, ...],
    max_years: int = MAX_LOOKBACK_YEARS,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Download and cache adjusted close history (BigQuery ETFs + yfinance fallback) for 1 hour."""
    return fetch_price_history_with_source(tickers=tickers, max_years=max_years)


def fetch_price_history(
    tickers: tuple[str, ...],
    max_years: int = MAX_LOOKBACK_YEARS,
) -> pd.DataFrame:
    """Backwards-compatible cached price history wrapper returning only the DataFrame."""
    history, _ = fetch_price_history_cached(tickers=tickers, max_years=max_years)
    return history


def load_market_data(
    tickers: tuple[str, ...],
    lookback_years: int,
) -> tuple[PriceBundle, pd.DataFrame]:
    """Load cached market history and return active lookback bundle + full history."""
    max_years = max(MAX_LOOKBACK_YEARS, lookback_years)
    history, _ = fetch_price_history_cached(tickers=tickers, max_years=max_years)
    bundle = slice_price_bundle(history=history, tickers=tickers, lookback_years=lookback_years)
    return bundle, history


def load_market_data_with_sources(
    tickers: tuple[str, ...],
    lookback_years: int,
) -> tuple[PriceBundle, pd.DataFrame, dict[str, str]]:
    """Load cached market history along with per-ticker data source metadata ('bigquery' | 'yfinance')."""
    max_years = max(MAX_LOOKBACK_YEARS, lookback_years)
    history, source_map = fetch_price_history_cached(tickers=tickers, max_years=max_years)
    bundle = slice_price_bundle(history=history, tickers=tickers, lookback_years=lookback_years)
    return bundle, history, source_map


@st.cache_data(ttl=1800, show_spinner=False)
def _fetch_signal_bus_snapshot_json() -> dict:
    """Fetch and serialize the 4-spoke BigQuery Signal Bus snapshot in Streamlit RAM cache (30m)."""
    try:
        snapshot = BigQuerySignalBusClient().fetch_snapshot()
        return snapshot.model_dump(mode="json")
    except Exception as exc:
        return SignalBusSnapshot.offline_fallback(reason=str(exc)[:180]).model_dump(mode="json")


def load_signal_bus_snapshot() -> SignalBusSnapshot:
    """Return the cached typed SignalBusSnapshot (gracefully degrading offline if BQ fails)."""
    payload = _fetch_signal_bus_snapshot_json()
    return SignalBusSnapshot.model_validate(payload)


@st.cache_data(ttl=3600, show_spinner=False)
def load_macro_history(start_date: str = "2019-01-01") -> pd.DataFrame:
    """Cache monthly historical macro cycle signals from BigQuery for 1 hour."""
    try:
        return BigQuerySignalBusClient().fetch_macro_history(start_date=start_date)
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=3600, show_spinner=False)
def load_credit_spread_history(start_date: str = "2019-01-01") -> pd.DataFrame:
    """Cache daily historical credit spreads from BigQuery for 1 hour."""
    try:
        return BigQuerySignalBusClient().fetch_credit_spread_history(start_date=start_date)
    except Exception:
        return pd.DataFrame()
