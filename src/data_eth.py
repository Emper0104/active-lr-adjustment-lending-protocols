"""Brick 01: Daily ETH-USD price loader and chronological splitter.

Pure, importable functions only:
- No top-level execution code.
- No plotting calls.
- No imports from other project modules.

Intended workspace location: sandbox/01_data_loader_draft.py
Promote after audit to:       src/01_data_loader.py (or src/data_loader.py)
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal, overload
import warnings

import numpy as np
import pandas as pd
import yfinance as yf


def _parse_utc_midnight(date_str: str, param_name: str) -> pd.Timestamp:
    """Parse a date string into a timezone-aware UTC midnight Timestamp."""
    try:
        ts = pd.Timestamp(date_str)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {param_name} date string: {date_str!r}") from exc

    if pd.isna(ts):
        raise ValueError(f"{param_name} cannot be NaT/empty: {date_str!r}")

    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")

    return ts.normalize()


def _extract_close_series(raw_df: pd.DataFrame, ticker: str) -> pd.Series:
    """Extract a 1D numeric 'close' Series from raw yfinance or CSV DataFrames."""
    if isinstance(raw_df.columns, pd.MultiIndex):
        lvl0 = [str(c).lower() for c in raw_df.columns.get_level_values(0)]
        lvl1 = [str(c).lower() for c in raw_df.columns.get_level_values(1)]

        # Standard yfinance layout: level 0 = field ('Close'), level 1 = ticker ('ETH-USD')
        if "close" in lvl0:
            close_frame = raw_df.loc[:, [str(c).lower() == "close" for c in raw_df.columns.get_level_values(0)]]
            if isinstance(close_frame, pd.DataFrame):
                matching_cols = [
                    col for col in close_frame.columns if str(col[1]).upper() == ticker.upper()
                ]
                if len(matching_cols) == 1:
                    return close_frame[matching_cols[0]]
                if close_frame.shape[1] == 1:
                    return close_frame.iloc[:, 0]
                raise ValueError(
                    f"Multiple 'Close' columns found for MultiIndex input and ticker "
                    f"{ticker!r} could not be uniquely matched: {list(close_frame.columns)}"
                )
            return close_frame

        # Alternative swapped layout: level 0 = ticker, level 1 = field
        if "close" in lvl1:
            matching_cols = [
                col
                for col in raw_df.columns
                if str(col[0]).upper() == ticker.upper() and str(col[1]).lower() == "close"
            ]
            if len(matching_cols) == 1:
                return raw_df[matching_cols[0]]

        raise ValueError(f"Could not find 'Close' column in MultiIndex columns: {list(raw_df.columns)}")

    lower_map = {str(col).lower(): col for col in raw_df.columns}
    if "close" not in lower_map:
        raise ValueError(f"Input DataFrame must contain a 'close' or 'Close' column. Found: {list(raw_df.columns)}")
    close_col = raw_df[lower_map["close"]]
    if isinstance(close_col, pd.DataFrame):
        raise ValueError("Multiple 'close'/'Close' columns found in input DataFrame.")
    return close_col


def _read_cache(cache_path: Path) -> pd.DataFrame:
    """Read a cached daily DataFrame from Parquet or CSV."""
    suffix = cache_path.suffix.lower()
    if suffix == ".parquet":
        return pd.read_parquet(cache_path)
    if suffix == ".csv":
        return pd.read_csv(cache_path)
    raise ValueError(f"Unsupported cache file format {suffix!r}. Use '.parquet' or '.csv'.")


def _write_cache(df: pd.DataFrame, cache_path: Path) -> None:
    """Persist cleaned daily DataFrame to Parquet or CSV."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = cache_path.suffix.lower()
    if suffix == ".parquet":
        df.to_parquet(cache_path)
    elif suffix == ".csv":
        df.to_csv(cache_path, index_label="date")
    else:
        raise ValueError(f"Unsupported cache file format {suffix!r}. Use '.parquet' or '.csv'.")


def clean_daily_close(raw_df: pd.DataFrame, ticker: str = "ETH-USD") -> pd.DataFrame:
    """Clean raw daily price data into a gap-free UTC daily 'close' DataFrame.

    Cleaning rules:
    1. Handles both single-level columns and yfinance MultiIndex columns.
    2. Accepts either a DatetimeIndex or a 'date'/'Date' column.
    3. Normalizes timestamps to UTC midnight, sorts ascending, deduplicates (keeping last).
    4. Converts 'close' to float64, drops leading/all-NaN rows, checks finiteness and > 0.
    5. Reindexes to a continuous daily calendar ('D') and applies strictly causal
       forward-fill (ffill) to avoid look-ahead leakage.

    Parameters
    ----------
    raw_df : pd.DataFrame
        Raw historical price table (e.g., from ``yfinance.download`` or local CSV).
    ticker : str, default "ETH-USD"
        Ticker symbol used to disambiguate MultiIndex columns when multiple tickers exist.

    Returns
    -------
    pd.DataFrame
        DataFrame with a continuous daily UTC ``DatetimeIndex`` named ``"date"``
        and a single ``float64`` column named ``"close"``.
    """
    if raw_df is None or raw_df.empty:
        raise ValueError("Input raw_df is empty; no price data to clean.")

    df = raw_df.copy()

    # Extract index timestamps from either a 'date'/'Date' column or the existing index
    if not isinstance(df.columns, pd.MultiIndex):
        lower_map = {str(col).lower(): col for col in df.columns}
        if "date" in lower_map:
            dates = pd.to_datetime(df[lower_map["date"]], utc=True, errors="raise")
            df = df.set_index(dates)
        else:
            df.index = pd.to_datetime(df.index, utc=True, errors="raise")
    else:
        df.index = pd.to_datetime(df.index, utc=True, errors="raise")

    close_series = _extract_close_series(df, ticker=ticker)
    close_values = pd.to_numeric(close_series, errors="coerce").astype("float64")

    cleaned = pd.DataFrame({"close": close_values.to_numpy()}, index=df.index.normalize())
    cleaned.index.name = "date"

    # Sort chronologically and drop duplicate dates (keep latest record)
    cleaned = cleaned.sort_index()
    cleaned = cleaned[~cleaned.index.duplicated(keep="last")]

    # Drop completely empty rows before continuous calendar alignment
    cleaned = cleaned.dropna(subset=["close"])
    if cleaned.empty:
        raise ValueError("No valid numeric 'close' prices remain after dropping NaNs.")

    # Enforce continuous 24/7 crypto daily calendar with causal forward-fill only
    full_calendar = pd.date_range(
        start=cleaned.index.min(),
        end=cleaned.index.max(),
        freq="D",
        tz="UTC",
        name="date",
    )
    cleaned = cleaned.reindex(full_calendar).ffill()

    # Strict numerical sanity checks
    values = cleaned["close"].to_numpy()
    if not np.all(np.isfinite(values)):
        raise ValueError("Cleaned 'close' series contains non-finite values (NaN or inf).")
    if not np.all(values > 0.0):
        raise ValueError("Cleaned 'close' series contains non-positive prices (<= 0).")

    return cleaned


@overload
def load_eth_daily(
    start: str = ...,
    end: str | None = ...,
    *,
    ticker: str = ...,
    split_date: None = ...,
    cache_path: str | Path | None = ...,
    refresh: bool = ...,
) -> pd.DataFrame: ...


@overload
def load_eth_daily(
    start: str = ...,
    end: str | None = ...,
    *,
    ticker: str = ...,
    split_date: str,
    cache_path: str | Path | None = ...,
    refresh: bool = ...,
) -> tuple[pd.DataFrame, pd.DataFrame]: ...


def load_eth_daily(
    start: str = "2020-01-01",
    end: str | None = None,
    *,
    ticker: str = "ETH-USD",
    split_date: str | None = None,
    cache_path: str | Path | None = None,
    refresh: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, pd.DataFrame]:
    """Download (or load cached) daily ETH-USD close prices with optional train/test split.

    Parameters
    ----------
    start : str, default "2020-01-01"
        Inclusive start date (ISO string, e.g. ``"2023-01-01"``).
    end : str or None, default None
        Exclusive end date (matches ``yfinance`` convention: ``end="2026-01-01"``
        includes data through ``2025-12-31``). If ``None``, fetches up to latest available.
    ticker : str, default "ETH-USD"
        Yahoo Finance ticker symbol.
    split_date : str or None, default None
        Optional chronological split boundary (ISO string).
        - If ``None``: returns a single cleaned ``pd.DataFrame``.
        - If provided: returns ``(train_df, test_df)`` where:
            * ``train_df`` contains rows strictly **before** ``split_date`` (``index < split_date``)
            * ``test_df`` contains rows **on or after** ``split_date`` (``index >= split_date``)
          guaranteeing zero overlapping dates and zero look-ahead leakage.
    cache_path : str, Path, or None, default None
        Optional local ``.parquet`` or ``.csv`` file path to cache the cleaned full series.
        When present and ``refresh=False``, reads strictly from disk (no network request).
    refresh : bool, default False
        If ``True``, bypasses any existing cache file, re-downloads from Yahoo Finance,
        and overwrites ``cache_path`` (if provided).

    Returns
    -------
    pd.DataFrame or tuple[pd.DataFrame, pd.DataFrame]
        Single gap-free UTC daily DataFrame (column ``["close"]``) if ``split_date is None``,
        otherwise ``(train_df, test_df)``.
    """
    start_ts = _parse_utc_midnight(start, "start")
    end_ts = _parse_utc_midnight(end, "end") if end is not None else None

    if end_ts is not None and start_ts >= end_ts:
        raise ValueError(f"start ({start}) must be strictly earlier than end ({end}).")

    split_ts: pd.Timestamp | None = None
    if split_date is not None:
        split_ts = _parse_utc_midnight(split_date, "split_date")
        if split_ts <= start_ts:
            raise ValueError(f"split_date ({split_date}) must be strictly after start ({start}).")
        if end_ts is not None and split_ts >= end_ts:
            raise ValueError(f"split_date ({split_date}) must be strictly before end ({end}).")

    cache_file = Path(cache_path) if cache_path is not None else None

    if cache_file is not None and cache_file.exists() and not refresh:
        cached_raw = _read_cache(cache_file)
        clean_df = clean_daily_close(cached_raw, ticker=ticker)

        expected_last = (end_ts - pd.Timedelta(days=1)) if end_ts is not None else None
        if clean_df.index.min() > start_ts or (
            expected_last is not None and clean_df.index.max() < expected_last
        ):
            warnings.warn(
                f"Cached data ({clean_df.index.min().date()} to {clean_df.index.max().date()}) "
                f"does not fully cover requested window [{start}, {end}). "
                f"Pass refresh=True to re-download.",
                UserWarning,
                stacklevel=2,
            )

        # Slice strictly to requested [start, end)
        clean_df = clean_df.loc[clean_df.index >= start_ts]
        if end_ts is not None:
            clean_df = clean_df.loc[clean_df.index < end_ts]
        if clean_df.empty:
            raise ValueError(
                f"Cached file {cache_file} contains no rows inside [{start}, {end}). "
                f"Re-run with refresh=True."
            )
    else:
        raw_df = yf.download(
            tickers=ticker,
            start=start_ts.strftime("%Y-%m-%d"),
            end=end_ts.strftime("%Y-%m-%d") if end_ts is not None else None,
            interval="1d",
            auto_adjust=True,
            progress=False,
        )
        if raw_df is None or raw_df.empty:
            raise ValueError(
                f"No data returned by yfinance for ticker={ticker!r}, start={start!r}, end={end!r}."
            )
        clean_df = clean_daily_close(raw_df, ticker=ticker)
        # Enforce [start, end) strictly in case yfinance returns boundary bars
        clean_df = clean_df.loc[clean_df.index >= start_ts]
        if end_ts is not None:
            clean_df = clean_df.loc[clean_df.index < end_ts]
        if clean_df.empty:
            raise ValueError(f"Downloaded data has no rows inside [{start}, {end}).")

        if cache_file is not None:
            _write_cache(clean_df, cache_file)

    if split_ts is None:
        return clean_df

    train_df = clean_df.loc[clean_df.index < split_ts].copy()
    test_df = clean_df.loc[clean_df.index >= split_ts].copy()

    if train_df.empty or test_df.empty:
        raise ValueError(
            f"split_date ({split_date}) produced an empty split "
            f"(train_rows={len(train_df)}, test_rows={len(test_df)}) "
            f"for data range {clean_df.index.min().date()} to {clean_df.index.max().date()}."
        )

    return train_df, test_df
