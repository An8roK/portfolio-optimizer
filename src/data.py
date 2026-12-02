"""Backwards-compatible re-exports for market data ingestion (delegates to core.engine & ui.cache)."""

from core.engine.data import (
    BENCHMARK_TICKER,
    MAX_LOOKBACK_YEARS,
    MIN_OVERLAP_DAYS,
    DataValidationError,
    PriceBundle,
    parse_tickers,
    slice_price_bundle,
)
from ui.cache import fetch_price_history, load_market_data

__all__ = [
    "BENCHMARK_TICKER",
    "MAX_LOOKBACK_YEARS",
    "MIN_OVERLAP_DAYS",
    "DataValidationError",
    "PriceBundle",
    "fetch_price_history",
    "load_market_data",
    "parse_tickers",
    "slice_price_bundle",
]
