"""Streamlit-free market data fetching, alignment, and validation using Yahoo Finance."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta
import re

import pandas as pd
import yfinance as yf

BENCHMARK_TICKER = "SPY"
MAX_LOOKBACK_YEARS = 10
MIN_OVERLAP_DAYS = 30
# Allow standard Yahoo Finance symbols (letters, digits, dot, hyphen, caret, equals).
_TICKER_PATTERN = re.compile(r"^[A-Z0-9.\-^=]{1,12}$")


class DataValidationError(ValueError):
    """Raised when user ticker input or fetched market data fails validation."""


@dataclass(frozen=True)
class PriceBundle:
    """Aligned adjusted close prices for the user basket and SPY benchmark."""

    asset_prices: pd.DataFrame
    benchmark_prices: pd.Series
    requested_years: int
    actual_years: float
    start_date: pd.Timestamp
    end_date: pd.Timestamp
    truncated: bool


def parse_tickers(raw_text: str) -> list[str]:
    """Parse, normalize, deduplicate, and validate a user-entered ticker basket."""
    if not raw_text or not raw_text.strip():
        raise DataValidationError(
            "Please enter at least 2 valid ticker symbols (for example: AAPL, MSFT, NVDA, TLT, GLD)."
        )

    tokens = [tok.strip().upper() for tok in re.split(r"[\s,;]+", raw_text.strip()) if tok.strip()]
    unique_tickers: list[str] = list(dict.fromkeys(tokens))
    malformed = [t for t in unique_tickers if not _TICKER_PATTERN.match(t)]
    if malformed:
        raise DataValidationError(
            f"Invalid ticker symbol format: {', '.join(malformed)}. "
            "Use standard Yahoo Finance symbols separated by commas."
        )

    if len(unique_tickers) < 2:
        raise DataValidationError(
            "Please enter at least 2 unique ticker symbols to run portfolio optimization."
        )

    return unique_tickers


def _extract_adjusted_close(raw: pd.DataFrame, requested: list[str]) -> pd.DataFrame:
    """Normalize yfinance download output into a flat DataFrame of adjusted closes."""
    if raw is None or raw.empty:
        return pd.DataFrame(columns=requested)

    if isinstance(raw.columns, pd.MultiIndex):
        level_0 = raw.columns.get_level_values(0)
        level_1 = raw.columns.get_level_values(1)

        if "Close" in level_0:
            close_df = raw["Close"].copy()
        elif "Adj Close" in level_0:
            close_df = raw["Adj Close"].copy()
        elif "Close" in level_1:
            close_df = raw.xs("Close", axis=1, level=1).copy()
        elif "Adj Close" in level_1:
            close_df = raw.xs("Adj Close", axis=1, level=1).copy()
        else:
            raise DataValidationError(
                "Unexpected data format returned by Yahoo Finance (missing Close prices)."
            )
    else:
        col_name = "Close" if "Close" in raw.columns else "Adj Close"
        if col_name not in raw.columns:
            raise DataValidationError(
                "Unexpected data format returned by Yahoo Finance (missing Close prices)."
            )
        close_df = raw[[col_name]].rename(columns={col_name: requested[0]}).copy()

    if isinstance(close_df, pd.Series):
        close_df = close_df.to_frame(name=requested[0])

    for ticker in requested:
        if ticker not in close_df.columns:
            close_df[ticker] = pd.NA

    close_df = close_df[requested].apply(pd.to_numeric, errors="coerce")

    idx = pd.to_datetime(close_df.index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    close_df.index = idx
    close_df = close_df.sort_index()
    close_df = close_df[~close_df.index.duplicated(keep="last")]
    return close_df


def fetch_price_history_with_source(
    tickers: tuple[str, ...],
    max_years: int = MAX_LOOKBACK_YEARS,
    use_bq_etf_cache: bool = True,
    bq_client: object | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """Download adjusted close prices using Gold BigQuery ETF cache first, falling back to yfinance.

    Returns (prices_df, source_map) where source_map[ticker] is 'bigquery' or 'yfinance'.
    """
    download_tickers = list(dict.fromkeys([*tickers, BENCHMARK_TICKER]))
    end_dt = date.today() + timedelta(days=1)
    start_dt = end_dt - timedelta(days=int(max_years * 365.25) + 21)

    source_map: dict[str, str] = {}
    frames: list[pd.DataFrame] = []
    remaining: list[str] = list(download_tickers)

    if use_bq_etf_cache:
        try:
            from core.signals.client import BigQuerySignalBusClient

            signal_client = BigQuerySignalBusClient(bq_client=bq_client)
            bq_df = signal_client.fetch_etf_prices(download_tickers, lookback_years=max_years)
            if not bq_df.empty:
                valid_bq_cols = [
                    t for t in download_tickers if t in bq_df.columns and bq_df[t].dropna().shape[0] >= 2
                ]
                if valid_bq_cols:
                    frames.append(bq_df[valid_bq_cols])
                    for t in valid_bq_cols:
                        source_map[t] = "bigquery"
                    remaining = [t for t in download_tickers if t not in set(valid_bq_cols)]
        except Exception:
            # BigQuery unavailability must never break stateless market data loading.
            remaining = list(download_tickers)

    if remaining:
        try:
            raw = yf.download(
                tickers=remaining,
                start=start_dt.isoformat(),
                end=end_dt.isoformat(),
                auto_adjust=True,
                progress=False,
                # Disable multi-threaded downloads to prevent yfinance SQLite cache locks on Windows.
                threads=False,
            )
        except Exception as exc:
            raise DataValidationError(
                f"Unable to download market data from Yahoo Finance: {exc}"
            ) from exc

        yf_prices = _extract_adjusted_close(raw, remaining)
        if not yf_prices.empty:
            frames.append(yf_prices)
            for t in remaining:
                if t in yf_prices.columns and yf_prices[t].dropna().shape[0] >= 2:
                    source_map[t] = "yfinance"

    if not frames:
        raise DataValidationError(
            "No historical price data was returned from BigQuery or Yahoo Finance. "
            "Check your internet connection and verify the ticker symbols."
        )

    prices = pd.concat(frames, axis=1)
    prices = prices.loc[:, ~prices.columns.duplicated(keep="first")]
    for ticker in download_tickers:
        if ticker not in prices.columns:
            prices[ticker] = pd.NA
    prices = prices[download_tickers].sort_index()

    if prices.empty or prices.dropna(how="all").empty:
        raise DataValidationError(
            "No historical price data was returned from Yahoo Finance. "
            "Check your internet connection and verify the ticker symbols."
        )

    invalid_tickers = [t for t in download_tickers if prices[t].dropna().shape[0] < 2]
    if invalid_tickers:
        if BENCHMARK_TICKER in invalid_tickers and len(invalid_tickers) == 1:
            raise DataValidationError(
                "Unable to retrieve benchmark data for SPY from Yahoo Finance."
            )
        user_invalid = [t for t in invalid_tickers if t != BENCHMARK_TICKER]
        raise DataValidationError(
            f"Invalid, delisted, or unavailable ticker(s): {', '.join(user_invalid)}. "
            "Remove or correct these symbols and try again."
        )

    return prices.dropna(how="all"), source_map


def fetch_price_history_raw(
    tickers: tuple[str, ...],
    max_years: int = MAX_LOOKBACK_YEARS,
    use_bq_etf_cache: bool = True,
    bq_client: object | None = None,
) -> pd.DataFrame:
    """Download adjusted close prices for tickers plus SPY (stateless, no Streamlit dependency)."""
    prices, _ = fetch_price_history_with_source(
        tickers=tickers,
        max_years=max_years,
        use_bq_etf_cache=use_bq_etf_cache,
        bq_client=bq_client,
    )
    return prices


def slice_price_bundle(
    history: pd.DataFrame,
    tickers: tuple[str, ...],
    lookback_years: int,
) -> PriceBundle:
    """Slice a trailing lookback window and align trading dates cleanly across assets + SPY."""
    if history.empty:
        raise DataValidationError("Historical price table is empty.")

    required_cols = list(dict.fromkeys([*tickers, BENCHMARK_TICKER]))
    missing = [col for col in required_cols if col not in history.columns]
    if missing:
        raise DataValidationError(f"Missing price columns for: {', '.join(missing)}.")

    latest_date = history.index.max()
    cutoff_date = latest_date - pd.DateOffset(years=lookback_years)

    window = history.loc[history.index >= cutoff_date, required_cols]
    aligned = window.dropna(how="any")

    if len(aligned) < MIN_OVERLAP_DAYS:
        raise DataValidationError(
            f"Only {len(aligned)} overlapping trading days were found for "
            f"{', '.join(tickers)} and {BENCHMARK_TICKER}. "
            f"At least {MIN_OVERLAP_DAYS} overlapping trading days are required."
        )

    asset_prices = aligned[list(tickers)].copy()
    benchmark_prices = aligned[BENCHMARK_TICKER].copy()

    start_ts = aligned.index.min()
    end_ts = aligned.index.max()
    actual_years = max((end_ts - start_ts).days / 365.25, 0.01)
    truncated = actual_years < (lookback_years - 0.25)

    return PriceBundle(
        asset_prices=asset_prices,
        benchmark_prices=benchmark_prices,
        requested_years=lookback_years,
        actual_years=actual_years,
        start_date=start_ts,
        end_date=end_ts,
        truncated=truncated,
    )


def load_market_data_raw(
    tickers: tuple[str, ...],
    lookback_years: int,
) -> tuple[PriceBundle, pd.DataFrame]:
    """Load market history without UI caching and return active bundle + full history."""
    max_years = max(MAX_LOOKBACK_YEARS, lookback_years)
    history = fetch_price_history_raw(tickers=tickers, max_years=max_years)
    bundle = slice_price_bundle(history=history, tickers=tickers, lookback_years=lookback_years)
    return bundle, history
