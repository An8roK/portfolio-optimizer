"""Streamlit RAM caching wrappers around pure stateless core.engine.data functions."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from core.engine.data import (
    MAX_LOOKBACK_YEARS,
    PriceBundle,
    fetch_price_history_raw,
    slice_price_bundle,
)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_price_history(
    tickers: tuple[str, ...],
    max_years: int = MAX_LOOKBACK_YEARS,
) -> pd.DataFrame:
    """Download and cache Yahoo Finance adjusted close history in RAM for 1 hour."""
    return fetch_price_history_raw(tickers=tickers, max_years=max_years)


def load_market_data(
    tickers: tuple[str, ...],
    lookback_years: int,
) -> tuple[PriceBundle, pd.DataFrame]:
    """Load cached market history and return active lookback bundle + full history."""
    max_years = max(MAX_LOOKBACK_YEARS, lookback_years)
    history = fetch_price_history(tickers=tickers, max_years=max_years)
    bundle = slice_price_bundle(history=history, tickers=tickers, lookback_years=lookback_years)
    return bundle, history
