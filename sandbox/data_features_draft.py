"""Brick 1.2: RL Market & Sky Protocol Feature Extractor (Draft).

Splits exogenous RL data preparation into modular, strictly causal functions:
1. gather_raw_rl_market_data(...)      - Merges a caller-supplied ETH DataFrame (e.g. from
                                         data/raw/eth_historical.parquet, eth_train.parquet,
                                         eth_test.parquet, or Brick 1.1 load_eth_daily) with
                                         free DefiLlama protocol/stablecoin/DEX series.
2. clean_and_engineer_rl_features(...) - Cleans to a continuous UTC daily calendar (causal
                                         ffill only) and computes features aligned with
                                         RL_logic(Eng).pdf.
3. split_and_scale_rl_features(...)    - Applies the exact chronological split contract from
                                         Brick 1.1 (index < split_date / index >= split_date)
                                         and fits z-score normalization strictly on train rows.
4. calibrate_env_constants(...)        - Extracts optional Sky environment reference constants
                                         strictly from the train split.

Isolation & design rules:
- Pure, importable functions only (no top-level execution code, no plotting).
- Zero imports from other project modules.
- Zero yfinance dependency and ZERO built-in/hardcoded ETH file paths: callers always load
  their preferred ETH dataset externally and pass ``eth_df`` explicitly into
  ``gather_raw_rl_market_data(eth_df, ...)``.
- Free public DefiLlama APIs only (no API keys required).
- Endogenous protocol states tracked inside Brick 3 (vault debt D_{i,t}, simulated Surplus
  Buffer B_t, governance LR_{t-1}) are NOT fabricated here; historical DefiLlama series
  (DAI+USDS supply, Sky TVL, fees/revenue, ETH DEX volume) serve as real-world proxies and
  calibration anchors.

Intended workspace location: sandbox/rl_features_draft.py
Promote after audit to:       src/rl_features.py
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable
import json
import os
import ssl
import urllib.error
import urllib.request
import warnings

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Free public DefiLlama endpoints (no API key required)
# ---------------------------------------------------------------------------
DEFILLAMA_SKY_TVL_URL = "https://api.llama.fi/protocol/sky-lending"
DEFILLAMA_USDS_SUPPLY_URL = "https://stablecoins.llama.fi/stablecoin/209"
DEFILLAMA_DAI_SUPPLY_URL = "https://stablecoins.llama.fi/stablecoin/5"
DEFILLAMA_SKY_FEES_URL = "https://api.llama.fi/summary/fees/sky-lending?dataType=dailyFees"
DEFILLAMA_SKY_REVENUE_URL = "https://api.llama.fi/summary/fees/sky-lending?dataType=dailyRevenue"
DEFILLAMA_ETH_DEX_VOL_URL = (
    "https://api.llama.fi/overview/dexs/ethereum"
    "?excludeTotalDataChart=false&excludeTotalDataChartBreakdown=true&dataType=dailyVolume"
)

# Canonical raw columns emitted by gather_raw_rl_market_data
RAW_COLUMNS: tuple[str, ...] = (
    "eth_close",
    "eth_high",
    "eth_low",
    "eth_volume_usd",
    "tvl_usd",
    "dai_supply",
    "usds_supply",
    "daily_fees_usd",
    "daily_revenue_usd",
    "eth_dex_volume_usd",
)

# Default continuous feature columns normalized by split_and_scale_rl_features
DEFAULT_SCALE_COLS: tuple[str, ...] = (
    "log_return",
    "vol_10d",
    "vol_30d",
    "parkinson_vol_10d",
    "drawdown_30d",
    "debt_growth_1d",
    "system_leverage_proxy",
    "implied_stability_fee_apr",
    "fee_to_tvl_bps",
    "revenue_to_tvl_bps_30d",
    "liquidity_stress_ratio",
    "dex_depth_to_tvl_ratio",
)

_DATE_COL_NAMES: tuple[str, ...] = ("date", "datetime", "timestamp")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _require_dataframe(obj: Any, param_name: str) -> None:
    """Fail fast with a helpful error if caller passes a path/non-DataFrame."""
    if not isinstance(obj, pd.DataFrame):
        hint = (
            " Load the file first with pd.read_parquet(...) / pd.read_csv(...) "
            "or Brick 1.1 load_eth_daily(...)."
            if isinstance(obj, (str, Path))
            else ""
        )
        raise TypeError(
            f"{param_name} must be a pandas DataFrame, got {type(obj).__name__}.{hint}"
        )


def _parse_utc_midnight(date_str: str | pd.Timestamp, param_name: str) -> pd.Timestamp:
    """Parse a date string or Timestamp into timezone-aware UTC midnight."""
    try:
        ts = pd.Timestamp(date_str)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {param_name} date value: {date_str!r}") from exc

    if pd.isna(ts):
        raise ValueError(f"{param_name} cannot be NaT/empty: {date_str!r}")

    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")

    return ts.normalize()


def _extract_utc_date_index(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Resolve a UTC-midnight DatetimeIndex from df's index or a date/datetime column.

    Explicitly rejects integer/RangeIndex inputs lacking a date column so pandas never
    silently coerces row numbers (0, 1, 2, ...) into 1970-01-01 nanosecond timestamps.
    """
    raw_dates: Any = None

    if isinstance(df.index, pd.DatetimeIndex):
        raw_dates = df.index
    elif isinstance(df.columns, pd.MultiIndex):
        # Check MultiIndex columns for a flattened Date/Datetime column (e.g., ('Date', ''))
        date_col = None
        for col in df.columns:
            parts = [str(p).strip().lower() for p in col]
            if any(p in _DATE_COL_NAMES for p in parts):
                date_col = col
                break
        if date_col is not None:
            col_obj = df[date_col]
            if isinstance(col_obj, pd.DataFrame):
                raise ValueError(f"Multiple date columns matched {date_col!r}.")
            raw_dates = col_obj.to_numpy()
        elif isinstance(df.index, pd.RangeIndex) or pd.api.types.is_integer_dtype(df.index.dtype):
            raise ValueError(
                "Input DataFrame has an integer/RangeIndex and no 'date'/'Date' column."
            )
        else:
            raw_dates = df.index
    else:
        date_col = None
        for col in df.columns:
            if str(col).strip().lower() in _DATE_COL_NAMES:
                date_col = col
                break
        if date_col is not None:
            col_obj = df[date_col]
            if isinstance(col_obj, pd.DataFrame):
                raise ValueError(f"Multiple date columns matched {date_col!r}.")
            raw_dates = col_obj.to_numpy()
        elif isinstance(df.index, pd.RangeIndex) or pd.api.types.is_integer_dtype(df.index.dtype):
            raise ValueError(
                "Input DataFrame has an integer/RangeIndex and no 'date'/'Date' column."
            )
        else:
            raw_dates = df.index

    idx = pd.to_datetime(raw_dates, utc=True, errors="raise")
    if not isinstance(idx, pd.DatetimeIndex):
        idx = pd.DatetimeIndex(idx)
    if idx.isna().any():
        bad_count = int(idx.isna().sum())
        raise ValueError(f"Date index/column contains {bad_count} invalid/NaT timestamp(s).")

    idx = idx.normalize()
    idx.name = "date"
    return idx


def _normalize_date_index(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy indexed by sorted, deduplicated (keep='last') UTC-midnight 'date'."""
    out = df.copy()
    date_idx = _extract_utc_date_index(out)

    # Drop explicit date column if index was resolved from a column
    if not isinstance(out.index, pd.DatetimeIndex) and not isinstance(out.columns, pd.MultiIndex):
        drop_cols = [c for c in out.columns if str(c).strip().lower() in _DATE_COL_NAMES]
        if drop_cols:
            out = out.drop(columns=drop_cols)

    out.index = date_idx
    out = out.sort_index(kind="mergesort")
    out = out.loc[~out.index.duplicated(keep="last")]
    return out


def _read_cache(cache_path: Path) -> pd.DataFrame:
    """Read cached raw table from .parquet or .csv."""
    suffix = cache_path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(cache_path)
    elif suffix == ".csv":
        df = pd.read_csv(cache_path)
    else:
        raise ValueError(
            f"Unsupported cache file extension {suffix!r} for {cache_path}. "
            f"Use '.parquet' or '.csv'."
        )
    return _normalize_date_index(df)


def _write_cache(df: pd.DataFrame, cache_path: Path) -> None:
    """Persist DataFrame to .parquet or .csv, creating parent folders if needed."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = cache_path.suffix.lower()
    if suffix == ".parquet":
        df.to_parquet(cache_path)
    elif suffix == ".csv":
        df.to_csv(cache_path)
    else:
        raise ValueError(
            f"Unsupported cache file extension {suffix!r} for {cache_path}. "
            f"Use '.parquet' or '.csv'."
        )


def _is_ssl_cert_error(exc: BaseException) -> bool:
    """Return True if exc indicates a TLS certificate verification failure."""
    if isinstance(exc, ssl.SSLCertVerificationError):
        return True
    if isinstance(exc, urllib.error.URLError):
        reason = getattr(exc, "reason", None)
        if isinstance(reason, ssl.SSLCertVerificationError):
            return True
        if isinstance(reason, ssl.SSLError) and "CERTIFICATE_VERIFY_FAILED" in str(reason):
            return True
    return "CERTIFICATE_VERIFY_FAILED" in str(exc)


def _default_fetch_json(url: str, timeout: int = 30) -> Any:
    """Fetch JSON from a public HTTPS endpoint with verified TLS.

    Tries the system CA store first. If verification fails (common on macOS python.org
    builds missing linked root certificates) and SSL_CERT_FILE / SSL_CERT_DIR are unset,
    retries once with ``certifi``'s CA bundle while keeping full TLS verification enabled.
    """
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "defi-rl-risk-research/1.0",
            "Accept": "application/json",
        },
    )
    default_ctx = ssl.create_default_context()
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=default_ctx) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, ssl.SSLError) as exc:
        if (
            not _is_ssl_cert_error(exc)
            or os.environ.get("SSL_CERT_FILE")
            or os.environ.get("SSL_CERT_DIR")
        ):
            raise
        try:
            import certifi
        except ImportError as imp_exc:
            raise urllib.error.URLError(
                f"{exc} — macOS fix: run 'Install Certificates.command' in your "
                f"Python folder, or install certifi (`pip install certifi`)."
            ) from imp_exc
        certifi_ctx = ssl.create_default_context(cafile=certifi.where())
        with urllib.request.urlopen(req, timeout=timeout, context=certifi_ctx) as resp:
            return json.loads(resp.read().decode("utf-8"))


def _single_series(obj: pd.Series | pd.DataFrame, label: str) -> pd.Series:
    """Ensure selected column resolves unambiguously to a 1D Series."""
    if isinstance(obj, pd.DataFrame):
        raise ValueError(
            f"Ambiguous duplicate columns matched {label!r}: {list(obj.columns)}"
        )
    return obj


def _extract_eth_ohlcv(eth_df: pd.DataFrame, ticker: str = "ETH-USD") -> pd.DataFrame:
    """Extract normalized ETH OHLCV columns from any supported ETH DataFrame.

    Supports:
    - Brick 1.1 cleaned DataFrames: single column ``["close"]`` (e.g., ``eth_train.parquet``,
      ``eth_test.parquet``), with optional ``date`` column or UTC DatetimeIndex.
    - Raw yfinance DataFrames: single-level OHLCV (``Close``, ``High``, ``Low``, ``Volume``)
      or MultiIndex columns ``(field, ticker)`` / ``(ticker, field)`` (including empty ticker
      tags like ``("Close", "")``), e.g. ``eth_historical.parquet``, ``eth_train_raw.parquet``,
      ``eth_test_raw.parquet``.
    - Falls back to ``Adj Close`` / ``adj_close`` ONLY if ``Close`` / ``eth_close`` is absent.
    - Missing optional columns (``eth_high``, ``eth_low``, ``eth_volume_usd``) remain ``NaN``.
    """
    _require_dataframe(eth_df, "eth_df")
    if eth_df.empty:
        raise ValueError("eth_df is empty; pass a non-empty ETH price DataFrame.")

    # Resolve date index BEFORE dropping/selecting columns (fixes RangeIndex + 'date' col bug)
    date_idx = _extract_utc_date_index(eth_df)

    field_map = {
        "close": "eth_close",
        "eth_close": "eth_close",
        "high": "eth_high",
        "eth_high": "eth_high",
        "low": "eth_low",
        "eth_low": "eth_low",
        "volume": "eth_volume_usd",
        "eth_volume_usd": "eth_volume_usd",
    }
    fallback_close_keys = ("adj close", "adj_close", "adjclose")
    all_keys = set(field_map) | set(fallback_close_keys)
    ticker_upper = ticker.upper()

    extracted: dict[str, pd.Series] = {}

    if isinstance(eth_df.columns, pd.MultiIndex):
        lvl0_lower = [str(c).strip().lower() for c in eth_df.columns.get_level_values(0)]
        lvl1_lower = [str(c).strip().lower() for c in eth_df.columns.get_level_values(1)]

        def _pick_multi(field_idx: int, ticker_idx: int, field_key: str) -> pd.Series | None:
            candidates = [
                col
                for col in eth_df.columns
                if str(col[field_idx]).strip().lower() == field_key
            ]
            if not candidates:
                return None
            matched = [
                col for col in candidates if str(col[ticker_idx]).strip().upper() == ticker_upper
            ]
            if len(matched) == 1:
                return _single_series(eth_df[matched[0]], field_key)
            if len(candidates) == 1:
                return _single_series(eth_df[candidates[0]], field_key)
            # Disambiguate empty ticker label when multiple candidates exist
            non_empty = [col for col in candidates if str(col[ticker_idx]).strip() != ""]
            if len(non_empty) == 1:
                return _single_series(eth_df[non_empty[0]], field_key)
            raise ValueError(
                f"Multiple {field_key!r} columns found in MultiIndex eth_df and "
                f"ticker {ticker!r} could not be uniquely matched: {candidates}"
            )

        if any(k in lvl0_lower for k in all_keys):
            field_idx, ticker_idx = 0, 1
        elif any(k in lvl1_lower for k in all_keys):
            field_idx, ticker_idx = 1, 0
        else:
            raise ValueError(
                f"Could not locate ETH price columns in MultiIndex eth_df: {list(eth_df.columns)}"
            )

        for field_key, out_name in field_map.items():
            if out_name in extracted:
                continue
            picked = _pick_multi(field_idx, ticker_idx, field_key)
            if picked is not None:
                extracted[out_name] = picked

        if "eth_close" not in extracted:
            for fb_key in fallback_close_keys:
                picked = _pick_multi(field_idx, ticker_idx, fb_key)
                if picked is not None:
                    extracted["eth_close"] = picked
                    break
    else:
        # Single-level columns: guard against duplicate case-insensitive matches
        norm_cols: dict[str, list[Any]] = {}
        for col in eth_df.columns:
            norm_cols.setdefault(str(col).strip().lower(), []).append(col)

        def _pick_single(field_key: str) -> pd.Series | None:
            cols = norm_cols.get(field_key)
            if not cols:
                return None
            if len(cols) > 1:
                raise ValueError(
                    f"Duplicate columns match {field_key!r} in eth_df: {cols}"
                )
            return _single_series(eth_df[cols[0]], field_key)

        for field_key, out_name in field_map.items():
            if out_name in extracted:
                continue
            picked = _pick_single(field_key)
            if picked is not None:
                extracted[out_name] = picked

        if "eth_close" not in extracted:
            for fb_key in fallback_close_keys:
                picked = _pick_single(fb_key)
                if picked is not None:
                    extracted["eth_close"] = picked
                    break

    if "eth_close" not in extracted:
        raise ValueError(
            "eth_df must contain a 'close' / 'Close' / 'eth_close' (or 'Adj Close') column. "
            f"Got columns: {list(eth_df.columns)}"
        )

    out_data: dict[str, np.ndarray] = {}
    for col in ("eth_close", "eth_high", "eth_low", "eth_volume_usd"):
        if col in extracted:
            out_data[col] = pd.to_numeric(extracted[col], errors="coerce").to_numpy(dtype="float64")
        else:
            out_data[col] = np.full(len(date_idx), np.nan, dtype="float64")

    out = pd.DataFrame(out_data, index=date_idx)
    out.index.name = "date"
    out = out.sort_index(kind="mergesort")
    out = out.loc[~out.index.duplicated(keep="last")]

    if out["eth_close"].dropna().empty:
        raise ValueError("eth_df contains no valid numeric close prices.")

    return out[["eth_close", "eth_high", "eth_low", "eth_volume_usd"]]


def _parse_unix_daily_series(
    pairs: list[tuple[Any, Any]],
    series_name: str,
) -> pd.Series:
    """Convert (unix_timestamp_sec, numeric_value) pairs into a UTC-midnight Series."""
    if not pairs:
        return pd.Series(dtype="float64", name=series_name)

    ts_list = [p[0] for p in pairs]
    val_list = [p[1] for p in pairs]
    idx = pd.to_datetime(ts_list, unit="s", utc=True, errors="coerce").normalize()
    s = pd.Series(
        pd.to_numeric(val_list, errors="coerce"),
        index=idx,
        name=series_name,
        dtype="float64",
    )
    s = s.loc[s.index.notna()].sort_index(kind="mergesort")
    s.index.name = "date"
    s = s.loc[~s.index.duplicated(keep="last")]
    return s


def _parse_defillama_tvl(payload: dict[str, Any], series_name: str = "tvl_usd") -> pd.Series:
    """Parse https://api.llama.fi/protocol/{slug} JSON payload into daily TVL USD."""
    tvl_rows = payload.get("tvl")
    if not isinstance(tvl_rows, list) or not tvl_rows:
        raise ValueError("DefiLlama protocol TVL payload missing non-empty 'tvl' list.")
    pairs = [
        (row.get("date"), row.get("totalLiquidityUSD"))
        for row in tvl_rows
        if isinstance(row, dict) and "date" in row and "totalLiquidityUSD" in row
    ]
    return _parse_unix_daily_series(pairs, series_name)


def _parse_defillama_stablecoin_supply(
    payload: dict[str, Any],
    series_name: str,
    chains: tuple[str, ...] | None = None,
) -> pd.Series:
    """Parse https://stablecoins.llama.fi/stablecoin/{id} JSON payload into circulating USD supply.

    Handles both top-level ``tokens`` aggregate history (when ``chains is None``) and
    per-chain ``chainBalances[chain]["tokens"]`` breakdowns.
    """
    if chains is None and isinstance(payload.get("tokens"), list) and payload["tokens"]:
        pairs = []
        for row in payload["tokens"]:
            if not isinstance(row, dict) or "date" not in row:
                continue
            circ = row.get("circulating")
            val = circ.get("peggedUSD") if isinstance(circ, dict) else None
            pairs.append((row.get("date"), val))
        s = _parse_unix_daily_series(pairs, series_name)
        if not s.empty:
            return s

    chain_balances = payload.get("chainBalances")
    if not isinstance(chain_balances, dict) or not chain_balances:
        raise ValueError(
            f"DefiLlama stablecoin payload for {series_name!r} missing 'tokens' and 'chainBalances'."
        )

    target_chains = list(chains) if chains is not None else list(chain_balances.keys())
    chain_series: dict[str, pd.Series] = {}

    for ch in target_chains:
        ch_obj = chain_balances.get(ch)
        if not isinstance(ch_obj, dict):
            continue
        tokens = ch_obj.get("tokens")
        if not isinstance(tokens, list) or not tokens:
            continue
        pairs = []
        for row in tokens:
            if not isinstance(row, dict) or "date" not in row:
                continue
            circ = row.get("circulating")
            val = circ.get("peggedUSD") if isinstance(circ, dict) else None
            pairs.append((row.get("date"), val))
        s = _parse_unix_daily_series(pairs, ch)
        if not s.empty:
            chain_series[ch] = s

    if not chain_series:
        return pd.Series(dtype="float64", name=series_name)

    combined = pd.DataFrame(chain_series).sort_index(kind="mergesort")
    # Causal forward-fill per chain after launch avoids dips when a chain skips a snapshot
    combined = combined.ffill()
    total = combined.sum(axis=1, min_count=1).astype("float64")
    total.name = series_name
    total.index.name = "date"
    return total


def _parse_defillama_chart(payload: dict[str, Any], series_name: str) -> pd.Series:
    """Parse DefiLlama summary/overview 'totalDataChart' array [[unix_sec, value], ...]."""
    chart = payload.get("totalDataChart")
    if not isinstance(chart, list) or not chart:
        raise ValueError(
            f"DefiLlama chart payload for {series_name!r} missing non-empty 'totalDataChart'."
        )
    pairs = [
        (item[0], item[1])
        for item in chart
        if isinstance(item, (list, tuple)) and len(item) >= 2
    ]
    return _parse_unix_daily_series(pairs, series_name)


def _safe_divide(numerator: pd.Series, denominator: pd.Series) -> pd.Series:
    """Element-wise division returning NaN where denominator <= 0 or non-finite."""
    den = denominator.astype("float64")
    valid = np.isfinite(den) & (den > 0.0)
    out = pd.Series(np.nan, index=numerator.index, dtype="float64")
    out.loc[valid] = numerator.astype("float64").loc[valid] / den.loc[valid]
    return out.replace([np.inf, -np.inf], np.nan)


def _slice_date_window(
    df: pd.DataFrame,
    start_ts: pd.Timestamp | None,
    end_ts_excl: pd.Timestamp | None,
    end_ts_incl: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Slice DataFrame to [start_ts, end_ts_excl) or [start_ts, end_ts_incl]."""
    out = df
    if start_ts is not None:
        out = out.loc[out.index >= start_ts]
    if end_ts_excl is not None:
        out = out.loc[out.index < end_ts_excl]
    elif end_ts_incl is not None:
        out = out.loc[out.index <= end_ts_incl]
    return out.copy()


# ---------------------------------------------------------------------------
# Public Function 1: Raw Data Gathering (caller passes eth_df directly)
# ---------------------------------------------------------------------------
def gather_raw_rl_market_data(
    eth_df: pd.DataFrame,
    start: str | None = None,
    end: str | None = None,
    *,
    ticker: str = "ETH-USD",
    include_defillama: bool = True,
    stablecoin_chains: tuple[str, ...] | None = None,
    strict_sources: bool = False,
    cache_path: str | Path | None = None,
    refresh: bool = False,
    timeout: int = 30,
    fetch_json: Callable[[str], Any] | None = None,
) -> pd.DataFrame:
    """Combine a caller-supplied ETH DataFrame with raw DefiLlama Sky/ETH series.

    Zero built-in file paths and zero ``yfinance`` downloads: load whichever ETH
    dataset you want in your notebook (e.g., ``data/raw/eth_historical.parquet``,
    ``data/processed/eth_train.parquet``, ``data/processed/eth_test.parquet``, or the
    output of Brick 1.1 ``load_eth_daily(...)``) and pass it directly as ``eth_df``.

    Free public DefiLlama endpoints (zero API keys required):
    - Protocol API: Sky Lending (formerly MakerDAO) TVL (``tvl_usd``).
    - Stablecoins API: DAI (id=5) and USDS (id=209) circulating USD supply.
    - Fees API: Sky Lending ``dailyFees`` and ``dailyRevenue``.
    - DEXs API: Ethereum aggregate daily DEX trading volume.

    Parameters
    ----------
    eth_df:
        Required ETH price/OHLCV ``pd.DataFrame``. Accepts single-column Brick 1.1
        DataFrames (``["close"]``) or full OHLCV single-/MultiIndex yfinance DataFrames.
    start, end:
        Optional date bounds ``[start, end)`` (exclusive ``end``, matching Brick 1.1).
        When ``None``, automatically spans the exact ``[min_date, max_date]`` of
        ``eth_df`` (capping DefiLlama pulls at ``eth_df.index.max()`` so no future
        rows leak past the supplied ETH dataset).
    ticker:
        Ticker label used only to disambiguate MultiIndex ``eth_df`` columns
        (default ``"ETH-USD"``).
    include_defillama:
        If ``True``, fetch DefiLlama protocol/stablecoin/DEX series. If ``False``,
        only ETH columns are populated and DefiLlama columns remain ``NaN``.
    stablecoin_chains:
        Optional tuple of chain names (e.g., ``("Ethereum",)``) when aggregating
        DAI/USDS supply from ``chainBalances``. Default ``None`` uses all chains.
    strict_sources:
        If ``True``, raise immediately if any DefiLlama endpoint fails. If ``False``,
        emit a ``UserWarning`` and leave that column as ``NaN``.
    cache_path, refresh:
        Optional caller-specified ``.parquet`` or ``.csv`` path for caching the merged
        raw output (no default path is built in). When provided, present, and
        ``refresh=False``, reads strictly from disk with zero network calls and emits
        a warning that ``eth_df`` was not re-merged.
    timeout:
        HTTP timeout (seconds) for DefiLlama requests.
    fetch_json:
        Optional injectable ``url -> parsed_json`` callable for offline testing.

    Returns
    -------
    pd.DataFrame
        Outer-joined raw daily table indexed by UTC midnight ``date`` with columns
        ``RAW_COLUMNS`` (dtype ``float64``). No imputation, rolling math, or scaling
        is applied here.
    """
    _require_dataframe(eth_df, "eth_df")

    start_ts = _parse_utc_midnight(start, "start") if start is not None else None
    end_ts = _parse_utc_midnight(end, "end") if end is not None else None
    if start_ts is not None and end_ts is not None and end_ts <= start_ts:
        raise ValueError(f"end ({end}) must be strictly after start ({start}).")

    cache_file = Path(cache_path) if cache_path is not None else None

    if cache_file is not None and cache_file.exists() and not refresh:
        warnings.warn(
            f"Reading cached merged raw table from {cache_file}; passed eth_df was not "
            f"re-merged. Pass refresh=True to rebuild from eth_df.",
            UserWarning,
            stacklevel=2,
        )
        cached = _read_cache(cache_file)
        if not cached.empty:
            if start_ts is not None and cached.index.min() > start_ts:
                warnings.warn(
                    f"Cached file {cache_file} starts at {cached.index.min().date()}, "
                    f"after requested start {start_ts.date()}. Re-run with refresh=True "
                    f"for full coverage.",
                    UserWarning,
                    stacklevel=2,
                )
            if end_ts is not None and cached.index.max() < (end_ts - pd.Timedelta(days=1)):
                warnings.warn(
                    f"Cached file {cache_file} ends at {cached.index.max().date()}, "
                    f"before requested end-1 {(end_ts - pd.Timedelta(days=1)).date()}. "
                    f"Re-run with refresh=True for full coverage.",
                    UserWarning,
                    stacklevel=2,
                )
        raw_df = _slice_date_window(cached, start_ts, end_ts)
        if raw_df.empty:
            raise ValueError(
                f"Cached file {cache_file} contains no rows inside [{start}, {end}). "
                f"Re-run with refresh=True."
            )
        for col in RAW_COLUMNS:
            if col not in raw_df.columns:
                raw_df[col] = np.nan
        return raw_df[list(RAW_COLUMNS)].astype("float64")

    # --- 1) Extract & slice caller-supplied ETH DataFrame ---
    eth_frame = _extract_eth_ohlcv(eth_df, ticker=ticker)
    eth_frame = _slice_date_window(eth_frame, start_ts, end_ts)
    if eth_frame.empty:
        raise ValueError(
            f"eth_df contains no rows inside [{start}, {end})."
        )

    # Cap outer join to eth_df bounds when start/end are omitted (prevents future rows)
    join_start_ts = start_ts if start_ts is not None else eth_frame.index.min()
    join_end_excl = end_ts
    join_end_incl = eth_frame.index.max() if end_ts is None else None

    series_map: dict[str, pd.Series] = {
        col: eth_frame[col] for col in ("eth_close", "eth_high", "eth_low", "eth_volume_usd")
    }

    # --- 2) Optional DefiLlama Protocol & Liquidity Proxies ---
    if include_defillama:
        getter: Callable[[str], Any] = (
            fetch_json if fetch_json is not None else (lambda u: _default_fetch_json(u, timeout=timeout))
        )
        specs: list[tuple[str, str, Callable[[dict[str, Any]], pd.Series]]] = [
            (
                "tvl_usd",
                DEFILLAMA_SKY_TVL_URL,
                lambda p: _parse_defillama_tvl(p, "tvl_usd"),
            ),
            (
                "dai_supply",
                DEFILLAMA_DAI_SUPPLY_URL,
                lambda p: _parse_defillama_stablecoin_supply(p, "dai_supply", chains=stablecoin_chains),
            ),
            (
                "usds_supply",
                DEFILLAMA_USDS_SUPPLY_URL,
                lambda p: _parse_defillama_stablecoin_supply(p, "usds_supply", chains=stablecoin_chains),
            ),
            (
                "daily_fees_usd",
                DEFILLAMA_SKY_FEES_URL,
                lambda p: _parse_defillama_chart(p, "daily_fees_usd"),
            ),
            (
                "daily_revenue_usd",
                DEFILLAMA_SKY_REVENUE_URL,
                lambda p: _parse_defillama_chart(p, "daily_revenue_usd"),
            ),
            (
                "eth_dex_volume_usd",
                DEFILLAMA_ETH_DEX_VOL_URL,
                lambda p: _parse_defillama_chart(p, "eth_dex_volume_usd"),
            ),
        ]

        for col_name, url, parser in specs:
            try:
                payload = getter(url)
                if not isinstance(payload, dict):
                    raise ValueError(
                        f"Expected JSON object from {url}, got {type(payload).__name__}."
                    )
                series_map[col_name] = parser(payload)
            except (urllib.error.URLError, TimeoutError, ValueError, KeyError, TypeError, OSError) as exc:
                if strict_sources:
                    raise RuntimeError(
                        f"Failed to fetch/parse {col_name!r} from {url}: {exc}"
                    ) from exc
                warnings.warn(
                    f"Skipping DefiLlama source {col_name!r} ({url}): {exc}",
                    UserWarning,
                    stacklevel=2,
                )
                series_map[col_name] = pd.Series(dtype="float64", name=col_name)
    else:
        for col_name in RAW_COLUMNS[4:]:
            series_map[col_name] = pd.Series(dtype="float64", name=col_name)

    raw_out = pd.DataFrame(series_map).sort_index(kind="mergesort")
    raw_out.index.name = "date"
    raw_out = raw_out.loc[~raw_out.index.duplicated(keep="last")]
    raw_out = _slice_date_window(raw_out, join_start_ts, join_end_excl, join_end_incl)

    for col in RAW_COLUMNS:
        if col not in raw_out.columns:
            raw_out[col] = np.nan

    raw_out = raw_out[list(RAW_COLUMNS)].astype("float64")

    if raw_out.empty:
        raise ValueError(f"Gathered raw DataFrame is empty inside [{start}, {end}).")

    if cache_file is not None:
        _write_cache(raw_out, cache_file)

    return raw_out


# ---------------------------------------------------------------------------
# Public Function 2: Cleaning & Causal Feature Engineering
# ---------------------------------------------------------------------------
def clean_and_engineer_rl_features(
    raw_df: pd.DataFrame,
    *,
    vol_window_short: int = 10,
    vol_window_long: int = 30,
    fee_smooth_window: int = 7,
    dex_depth_window: int = 14,
    annualize_vol: bool = True,
    trading_days_per_year: int = 365,
    max_implied_fee_apr: float = 2.0,
    drop_warmup: bool = False,
) -> pd.DataFrame:
    """Clean raw daily series causally and compute RL flowchart-aligned features.

    Strictly causal rules (zero look-ahead leakage):
    - Continuous 24/7 UTC daily calendar (``freq="D"``).
    - Forward-fill (``ffill``) ONLY — never ``bfill`` or interpolation.
    - Exception strictly grounded in history: pre-launch ``usds_supply`` is set to ``0.0``
      ONLY on dates earlier than the first observed valid ``usds_supply`` where
      ``dai_supply`` is valid (prevents artificial jump during the 2024 DAI -> USDS upgrade).
    - ``eth_close`` must be finite and strictly positive (raises ``ValueError`` otherwise).
    - Non-negative series (volumes, TVL, supplies, fees) have negative API glitches masked
      to ``NaN`` before causal forward-filling. ``daily_revenue_usd`` retains negative values
      because net protocol revenue can legitimately turn negative during bad-debt/rate spikes.

    Feature mapping to ``RL_logic(Eng).pdf``:
    - ``P_t`` state:          ``eth_close``, ``log_return``
    - ``sigma_t`` state:      ``vol_10d`` (short), ``vol_30d`` (regime), ``parkinson_vol_10d``,
                              ``drawdown_30d``
    - ``D_{t-1}`` / TVL:      ``dai_supply``, ``usds_supply``, ``total_debt_proxy``,
                              ``debt_lag1``, ``debt_growth_1d``, ``tvl_usd``,
                              ``system_leverage_proxy``
    - Fee / ``B_t`` proxies:  ``daily_fees_usd``, ``daily_revenue_usd``,
                              ``implied_stability_fee_apr``, ``fee_to_tvl_bps``,
                              ``revenue_to_tvl_bps_30d``
    - ``delta_slip`` proxies: ``eth_dex_volume_usd``, ``dex_vol_ma_14d``,
                              ``liquidity_stress_ratio``, ``dex_depth_to_tvl_ratio``

    Note: ``vol_10d`` / ``vol_30d`` column names are always fixed to match downstream
    specs; when custom window lengths are passed they still populate those columns.
    """
    _require_dataframe(raw_df, "raw_df")
    if raw_df.empty:
        raise ValueError("raw_df must be a non-empty DataFrame.")

    for w_name, w_val in (
        ("vol_window_short", vol_window_short),
        ("vol_window_long", vol_window_long),
        ("fee_smooth_window", fee_smooth_window),
        ("dex_depth_window", dex_depth_window),
        ("trading_days_per_year", trading_days_per_year),
    ):
        if int(w_val) < 2:
            raise ValueError(f"{w_name} must be >= 2, got {w_val}.")

    df = _normalize_date_index(raw_df)

    # Convenience fallback so Brick 1.1 DataFrames with ['close'] plug in directly
    lower_map = {str(c).strip().lower(): c for c in df.columns}
    if "eth_close" not in df.columns and "close" in lower_map:
        df = df.rename(columns={lower_map["close"]: "eth_close"})

    if "eth_close" not in df.columns:
        raise ValueError(
            f"raw_df must contain 'eth_close' (or 'close'). Got columns: {list(df.columns)}"
        )

    # Ensure all canonical raw columns exist
    clean = pd.DataFrame(index=df.index)
    for col in RAW_COLUMNS:
        if col in df.columns:
            clean[col] = pd.to_numeric(_single_series(df[col], col), errors="coerce").astype("float64")
        else:
            clean[col] = np.nan

    # Validate eth_close strictly before reindexing
    close_vals = clean["eth_close"]
    non_null_close = close_vals.dropna()
    if non_null_close.empty:
        raise ValueError("eth_close contains no valid numeric values.")
    if not np.all(np.isfinite(non_null_close.to_numpy())):
        raise ValueError("eth_close contains non-finite values (inf / -inf).")
    if np.any(non_null_close.to_numpy() <= 0.0):
        bad_dates = non_null_close.loc[non_null_close <= 0.0].index[:5].strftime("%Y-%m-%d").tolist()
        raise ValueError(f"eth_close must be strictly positive (> 0). Invalid dates: {bad_dates}")

    # Mask impossible inf/-inf values in auxiliary series
    for col in RAW_COLUMNS[1:]:
        clean[col] = clean[col].replace([np.inf, -np.inf], np.nan)

    # Strict non-negativity for volumes, TVL, supplies, gross fees, and OHLC highs/lows
    non_negative_cols = (
        "eth_high",
        "eth_low",
        "eth_volume_usd",
        "tvl_usd",
        "dai_supply",
        "usds_supply",
        "daily_fees_usd",
        "eth_dex_volume_usd",
    )
    for col in non_negative_cols:
        neg_mask = clean[col] < 0.0
        if neg_mask.any():
            warnings.warn(
                f"Masked {int(neg_mask.sum())} negative value(s) in {col!r} to NaN.",
                UserWarning,
                stacklevel=2,
            )
            clean.loc[neg_mask, col] = np.nan

    # Strict positivity on high/low and consistency check high >= low
    for col in ("eth_high", "eth_low"):
        clean.loc[clean[col] <= 0.0, col] = np.nan
    bad_hl = (
        clean["eth_high"].notna()
        & clean["eth_low"].notna()
        & (clean["eth_high"] < clean["eth_low"])
    )
    if bad_hl.any():
        warnings.warn(
            f"Masked {int(bad_hl.sum())} row(s) where eth_high < eth_low to NaN.",
            UserWarning,
            stacklevel=2,
        )
        clean.loc[bad_hl, ["eth_high", "eth_low"]] = np.nan

    # Trim leading dates prior to first valid eth_close (avoids leading NaN prices from ffill-only)
    first_close_date = clean["eth_close"].first_valid_index()
    clean = clean.loc[first_close_date:]

    # Reindex to continuous 24/7 daily UTC calendar and apply strictly causal forward-fill
    full_idx = pd.date_range(
        start=clean.index.min(),
        end=clean.index.max(),
        freq="D",
        tz="UTC",
        name="date",
    )
    clean = clean.reindex(full_idx)

    # Pre-launch USDS fill = 0.0 ONLY where DAI exists strictly before first USDS observation
    first_usds = clean["usds_supply"].first_valid_index()
    if first_usds is not None:
        pre_launch_mask = (clean.index < first_usds) & clean["dai_supply"].notna()
        clean.loc[pre_launch_mask, "usds_supply"] = 0.0

    # Causal forward-fill on stock/level series (and OHLC/volume gaps)
    clean = clean.ffill()

    # Final price sanity invariant
    if clean["eth_close"].isna().any() or (clean["eth_close"] <= 0.0).any():
        raise ValueError("eth_close still contains NaN or non-positive values after causal cleaning.")

    # ------------------------------------------------------------------
    # Causal Feature Engineering (aligned with RL_logic(Eng).pdf)
    # ------------------------------------------------------------------
    out = pd.DataFrame(index=full_idx)
    out.index.name = "date"

    for col in RAW_COLUMNS:
        out[col] = clean[col].astype("float64")

    # 1) ETH Return & Volatility (P_t, sigma_t)
    ann_sqrt = float(np.sqrt(trading_days_per_year)) if annualize_vol else 1.0
    out["log_return"] = np.log(out["eth_close"] / out["eth_close"].shift(1))
    out["vol_10d"] = (
        out["log_return"].rolling(vol_window_short, min_periods=vol_window_short).std(ddof=1)
        * ann_sqrt
    )
    out["vol_30d"] = (
        out["log_return"].rolling(vol_window_long, min_periods=vol_window_long).std(ddof=1)
        * ann_sqrt
    )

    # Intraday Parkinson range volatility (when High/Low available)
    hl_ratio = _safe_divide(out["eth_high"], out["eth_low"])
    log_hl_sq = np.log(hl_ratio.where(hl_ratio > 0.0)) ** 2
    parkinson_factor = (float(trading_days_per_year) if annualize_vol else 1.0) / (
        4.0 * np.log(2.0)
    )
    park_mean = log_hl_sq.rolling(vol_window_short, min_periods=vol_window_short).mean()
    out["parkinson_vol_10d"] = np.sqrt(np.maximum(park_mean * parkinson_factor, 0.0))

    # Rolling peak drawdown (0 = at 30d high, -0.25 = 25% below 30d high)
    roll_peak = out["eth_close"].rolling(vol_window_long, min_periods=1).max()
    out["drawdown_30d"] = _safe_divide(out["eth_close"], roll_peak) - 1.0

    # 2) System Debt & Collateral Scale (D_{t-1}, TVL_0 proxies)
    out["total_debt_proxy"] = pd.concat([out["dai_supply"], out["usds_supply"]], axis=1).sum(
        axis=1, min_count=1
    )
    out["debt_lag1"] = out["total_debt_proxy"].shift(1)
    out["debt_growth_1d"] = _safe_divide(
        out["total_debt_proxy"] - out["debt_lag1"],
        out["debt_lag1"],
    )
    out["system_leverage_proxy"] = _safe_divide(out["total_debt_proxy"], out["tvl_usd"])

    # 3) Stability Fee, Yield & Buffer Flow Proxies (Fee_inc, r_b, B_t inflow)
    fees_roll = out["daily_fees_usd"].rolling(fee_smooth_window, min_periods=1).mean()
    debt_roll = out["debt_lag1"].rolling(fee_smooth_window, min_periods=1).mean()
    raw_implied_apr = float(trading_days_per_year) * _safe_divide(fees_roll, debt_roll)
    out["implied_stability_fee_apr"] = raw_implied_apr.clip(lower=0.0, upper=float(max_implied_fee_apr))

    out["fee_to_tvl_bps"] = 10_000.0 * _safe_divide(out["daily_fees_usd"], out["tvl_usd"])

    rev_roll_sum = out["daily_revenue_usd"].rolling(vol_window_long, min_periods=vol_window_long).sum()
    tvl_roll_mean = out["tvl_usd"].rolling(vol_window_long, min_periods=vol_window_long).mean()
    out["revenue_to_tvl_bps_30d"] = 10_000.0 * _safe_divide(rev_roll_sum, tvl_roll_mean)

    # 4) Market Depth & Auction Slippage Proxies (L_DEX, delta_slip)
    out["dex_vol_ma_14d"] = (
        out["eth_dex_volume_usd"].rolling(dex_depth_window, min_periods=dex_depth_window).mean()
    )
    out["liquidity_stress_ratio"] = _safe_divide(out["eth_dex_volume_usd"], out["dex_vol_ma_14d"])
    out["dex_depth_to_tvl_ratio"] = _safe_divide(out["dex_vol_ma_14d"], out["tvl_usd"])

    out = out.replace([np.inf, -np.inf], np.nan)

    if drop_warmup:
        required_warmup = [c for c in ("log_return", "vol_10d", "vol_30d") if c in out.columns]
        out = out.dropna(subset=required_warmup).copy()

    return out


# ---------------------------------------------------------------------------
# Public Function 3: Exact Chronological Split & Train-Only Z-Score Scaling
# ---------------------------------------------------------------------------
def split_and_scale_rl_features(
    features_df: pd.DataFrame,
    split_date: str,
    *,
    scale_cols: tuple[str, ...] | list[str] | None = None,
    clip_z: float = 5.0,
    drop_train_warmup: bool = True,
    required_test_cols: tuple[str, ...] = ("eth_close", "log_return", "vol_10d"),
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split causal features chronologically and fit z-score scaling strictly on train.

    Enforces the exact Brick 1.1 boundary rule:
    - ``train_df``: ``index < split_date``
    - ``test_df``:  ``index >= split_date``
    Because rolling features are computed causally on the continuous timeline BEFORE
    slicing at ``split_date``, day 0 of ``test_df`` receives real trailing history
    (zero NaN burn-in loss, zero look-ahead leakage).

    Returns
    -------
    (train_scaled, test_scaled, scaler_params)
        Raw columns are preserved untouched alongside new ``<col>_z`` normalized columns.
        ``scaler_params`` stores ``split_date``, per-column ``mean``, ``std``, and ``clip_z``
        fitted strictly on ``train_scaled``.
    """
    _require_dataframe(features_df, "features_df")
    if features_df.empty:
        raise ValueError("features_df must be a non-empty DataFrame.")
    if clip_z <= 0.0:
        raise ValueError(f"clip_z must be positive, got {clip_z}.")

    df = _normalize_date_index(features_df)
    split_ts = _parse_utc_midnight(split_date, "split_date")

    train_df = df.loc[df.index < split_ts].copy()
    test_df = df.loc[df.index >= split_ts].copy()

    if train_df.empty or test_df.empty:
        raise ValueError(
            f"split_date ({split_date}) produced an empty split "
            f"(train_rows={len(train_df)}, test_rows={len(test_df)}) "
            f"for range {df.index.min().date()} to {df.index.max().date()}."
        )

    cols_to_scale = (
        list(scale_cols)
        if scale_cols is not None
        else [c for c in DEFAULT_SCALE_COLS if c in df.columns]
    )

    if drop_train_warmup:
        req_train = [c for c in required_test_cols if c in train_df.columns]
        if req_train:
            train_df = train_df.dropna(subset=req_train).copy()
        if train_df.empty:
            raise ValueError(
                "Dropping warmup NaNs left train_df empty. Extend start date earlier or "
                "pass drop_train_warmup=False."
            )

    missing_test_cols = [c for c in required_test_cols if c not in test_df.columns]
    if missing_test_cols:
        raise ValueError(f"Required test columns missing from features_df: {missing_test_cols}")
    bad_test_nans = {
        c: int(test_df[c].isna().sum())
        for c in required_test_cols
        if test_df[c].isna().any()
    }
    if bad_test_nans:
        raise ValueError(
            f"test_df contains NaNs in required columns {bad_test_nans}. "
            f"Ensure raw_df includes enough trailing history before split_date={split_date}."
        )

    stats: dict[str, dict[str, float]] = {}
    skipped_cols: list[str] = []

    for col in cols_to_scale:
        if col not in train_df.columns:
            skipped_cols.append(col)
            continue
        valid_train = train_df[col].dropna()
        if valid_train.empty:
            skipped_cols.append(col)
            continue

        mean_val = float(valid_train.mean())
        std_val = float(valid_train.std(ddof=0))
        stats[col] = {"mean": mean_val, "std": std_val}

        z_col = f"{col}_z"
        if std_val > 0.0 and np.isfinite(std_val):
            train_df[z_col] = ((train_df[col] - mean_val) / std_val).clip(-clip_z, clip_z)
            test_df[z_col] = ((test_df[col] - mean_val) / std_val).clip(-clip_z, clip_z)
        else:
            train_df[z_col] = np.where(train_df[col].notna(), 0.0, np.nan)
            test_df[z_col] = np.where(test_df[col].notna(), 0.0, np.nan)

    scaler_params: dict[str, Any] = {
        "split_date": split_ts.strftime("%Y-%m-%d"),
        "train_start": train_df.index.min().strftime("%Y-%m-%d"),
        "train_end": train_df.index.max().strftime("%Y-%m-%d"),
        "test_start": test_df.index.min().strftime("%Y-%m-%d"),
        "test_end": test_df.index.max().strftime("%Y-%m-%d"),
        "train_rows": int(len(train_df)),
        "test_rows": int(len(test_df)),
        "clip_z": float(clip_z),
        "stats": stats,
        "skipped_cols": skipped_cols,
    }

    return train_df, test_df, scaler_params


# ---------------------------------------------------------------------------
# Public Function 4: Train-Only Sky Environment Reference Calibration
# ---------------------------------------------------------------------------
def calibrate_env_constants(
    train_features_df: pd.DataFrame,
    *,
    total_eth_collateral: float = 10_000.0,
    lr_min: float = 1.30,
    lr_max: float = 2.00,
    initial_lr: float = 1.50,
    daily_lr_step: float = 0.03,
    alpha_adjust: float = 0.25,
    liquidation_penalty: float = 0.13,
    default_stability_fee_apr: float = 0.05,
    default_dex_depth_ratio: float = 0.80,
    initial_buffer_ratio: float = 0.02,
    burn_in_window: int = 30,
) -> dict[str, Any]:
    """Build a JSON-serializable Sky RL environment constant pack strictly from train data.

    Matches the exact constants and structure in ``RL_logic(Eng).pdf`` while surfacing
    empirical training-period anchors (stability fee APR, DEX depth/TVL ratio, rolling
    volatility quantiles, and trailing ``burn_in_prices``).
    """
    _require_dataframe(train_features_df, "train_features_df")
    if train_features_df.empty:
        raise ValueError("train_features_df must be non-empty.")
    if int(burn_in_window) < 1:
        raise ValueError(f"burn_in_window must be >= 1, got {burn_in_window}.")

    df = _normalize_date_index(train_features_df)
    if "eth_close" not in df.columns:
        raise ValueError("train_features_df must contain 'eth_close'.")

    valid_close = df["eth_close"].dropna()
    if valid_close.empty:
        raise ValueError("train_features_df['eth_close'] contains no valid numeric values.")

    p0 = float(valid_close.iloc[-1])
    tvl_0_sim = float(total_eth_collateral * p0)

    implied_rb = None
    if "implied_stability_fee_apr" in df.columns and df["implied_stability_fee_apr"].notna().any():
        implied_rb = float(df["implied_stability_fee_apr"].dropna().median())

    dex_ratio = None
    if "dex_depth_to_tvl_ratio" in df.columns and df["dex_depth_to_tvl_ratio"].notna().any():
        dex_ratio = float(df["dex_depth_to_tvl_ratio"].dropna().median())

    vol_10d_med = None
    vol_10d_p95 = None
    if "vol_10d" in df.columns and df["vol_10d"].notna().any():
        v = df["vol_10d"].dropna()
        vol_10d_med = float(v.median())
        vol_10d_p95 = float(v.quantile(0.95))

    leverage_med = None
    if "system_leverage_proxy" in df.columns and df["system_leverage_proxy"].notna().any():
        leverage_med = float(df["system_leverage_proxy"].dropna().median())

    burn_in_prices = [float(x) for x in valid_close.tail(int(burn_in_window)).tolist()]
    if len(burn_in_prices) < int(burn_in_window):
        warnings.warn(
            f"Only {len(burn_in_prices)} valid ETH prices available for requested "
            f"burn_in_window={burn_in_window}.",
            UserWarning,
            stacklevel=2,
        )

    return {
        "train_start": df.index.min().strftime("%Y-%m-%d"),
        "train_end": df.index.max().strftime("%Y-%m-%d"),
        "p0_usd": p0,
        "total_eth_collateral": float(total_eth_collateral),
        "tvl_0_sim_usd": tvl_0_sim,
        "initial_buffer_usd": float(initial_buffer_ratio * tvl_0_sim),
        "lr_min": float(lr_min),
        "lr_max": float(lr_max),
        "lr_center": float(0.5 * (lr_min + lr_max)),
        "lr_half_width": float(0.5 * (lr_max - lr_min)),
        "initial_lr": float(initial_lr),
        "daily_lr_step": float(daily_lr_step),
        "alpha_adjust": float(alpha_adjust),
        "liquidation_penalty": float(liquidation_penalty),
        "stability_fee_apr_default": float(default_stability_fee_apr),
        "stability_fee_apr_train_median": implied_rb,
        "dex_depth_to_tvl_default": float(default_dex_depth_ratio),
        "dex_depth_to_tvl_train_median": dex_ratio,
        "system_leverage_train_median": leverage_med,
        "vol_10d_train_median": vol_10d_med,
        "vol_10d_train_p95": vol_10d_p95,
        "reward_weights": {
            "yield_rew": 100.0,
            "clean_liq_pen": 5.0,
            "erosion_pen": 10.0,
            "bad_debt_pen": 50.0,
            "lr_turnover_pen": 0.05,
            "insolvency_terminal_pen": 10.0,
        },
        "burn_in_prices": burn_in_prices,
    }
