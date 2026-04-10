"""
fetch_and_label.py
──────────────────
Step 1: Download daily OHLCV prices for all insider-trade tickers via yfinance.
Step 2: Compute forward 30d / 90d returns vs S&P 500.
Step 3: Merge returns onto the insider signal table → fill label_30d / label_90d.

Usage:
    python scripts/fetch_and_label.py              # full run
    python scripts/fetch_and_label.py --only-label # skip download, just recompute labels

Output:
    data/prices/all_stock_prices.parquet           # raw OHLCV for all tickers
    data/features/insider_signals_labeled.parquet  # signal table with labels filled
"""

import os
import sys
import time
import argparse
import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT        = Path(__file__).resolve().parent.parent
DATA_DIR    = ROOT / "data" / "downloads"
PRICE_DIR   = ROOT / "data" / "prices"
FEAT_DIR    = ROOT / "data" / "features"
LOG_DIR     = ROOT / "logs"

PRICE_DIR.mkdir(parents=True, exist_ok=True)
FEAT_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)

RAW_PRICES_PATH   = PRICE_DIR / "all_stock_prices.parquet"
PROGRESS_PATH     = PRICE_DIR / "_download_progress.txt"    # tickers already done
SIGNALS_IN_PATH   = FEAT_DIR  / "insider_signals_features.parquet"
SIGNALS_OUT_PATH  = FEAT_DIR  / "insider_signals_labeled.parquet"

# ── Config ────────────────────────────────────────────────────────────────────
START_DATE    = "2010-01-01"   # one extra year of price history for momentum features
END_DATE      = "2025-06-01"   # cover full label horizon for 2025-01-01 signals
BATCH_SIZE    = 100            # tickers per yfinance batch call
SLEEP_BETWEEN = 2.0            # seconds between batches (respect rate limits)
MAX_RETRIES   = 3              # per batch on failure

FORWARD_DAYS  = [30, 90]       # calendar days forward for return computation

# ── Logging ───────────────────────────────────────────────────────────────────
log_file = LOG_DIR / f"fetch_and_label_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


# ══════════════════════════════════════════════════════════════════════════════
# STEP 1: Download prices
# ══════════════════════════════════════════════════════════════════════════════

def load_done_tickers() -> set:
    if PROGRESS_PATH.exists():
        return set(PROGRESS_PATH.read_text().strip().splitlines())
    return set()


def save_done_tickers(done: set):
    PROGRESS_PATH.write_text("\n".join(sorted(done)))


def download_batch(tickers: list, start: str, end: str) -> pd.DataFrame:
    """Download a batch of tickers; returns a tidy (date, ticker, close) DataFrame."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            raw = yf.download(
                tickers=tickers,
                start=start,
                end=end,
                auto_adjust=True,       # adjusted for splits/dividends
                progress=False,
                threads=True,
            )
            if raw.empty:
                return pd.DataFrame()

            # yfinance returns MultiIndex columns when >1 ticker
            if isinstance(raw.columns, pd.MultiIndex):
                close = raw["Close"].copy()
            else:
                # Single ticker → single-level columns
                close = raw[["Close"]].copy()
                close.columns = [tickers[0]]

            # Melt to tidy format
            close.index.name = "date"
            tidy = close.reset_index().melt(
                id_vars="date", var_name="symbol", value_name="close"
            )
            tidy = tidy.dropna(subset=["close"])
            tidy["date"] = pd.to_datetime(tidy["date"])
            return tidy

        except Exception as exc:
            log.warning(f"Batch attempt {attempt}/{MAX_RETRIES} failed: {exc}")
            time.sleep(SLEEP_BETWEEN * attempt)

    log.error(f"All retries exhausted for batch: {tickers[:5]}...")
    return pd.DataFrame()


def download_all_prices(tickers: list) -> pd.DataFrame:
    """Download prices for all tickers in batches, resuming if interrupted."""
    done = load_done_tickers()
    remaining = [t for t in tickers if t not in done]
    log.info(f"Tickers total: {len(tickers)} | Already done: {len(done)} | Remaining: {len(remaining)}")

    # Load any existing partial price file
    if RAW_PRICES_PATH.exists() and done:
        existing = pd.read_parquet(RAW_PRICES_PATH)
        log.info(f"Loaded {len(existing):,} existing price rows from {RAW_PRICES_PATH}")
    else:
        existing = pd.DataFrame()

    # Always add ^GSPC (S&P500 benchmark)
    sp_tickers = ["^GSPC"]
    batches = [remaining[i:i + BATCH_SIZE] for i in range(0, len(remaining), BATCH_SIZE)]

    all_parts = [existing]

    for idx, batch in enumerate(batches, 1):
        log.info(f"Batch {idx}/{len(batches)}: {len(batch)} tickers ({batch[0]}…{batch[-1]})")
        result = download_batch(batch, START_DATE, END_DATE)

        if not result.empty:
            all_parts.append(result)
            done.update(batch)
            save_done_tickers(done)
            log.info(f"  → {len(result):,} rows downloaded")
        else:
            log.warning(f"  → Empty result for batch {idx}")

        # Save intermediate checkpoint every 10 batches
        if idx % 10 == 0:
            checkpoint = pd.concat(all_parts, ignore_index=True)
            checkpoint = checkpoint.drop_duplicates(subset=["date", "symbol"])
            checkpoint.to_parquet(RAW_PRICES_PATH, index=False)
            log.info(f"  Checkpoint saved: {len(checkpoint):,} rows total")

        time.sleep(SLEEP_BETWEEN)

    # Download S&P500 separately (always refresh)
    log.info("Downloading ^GSPC benchmark...")
    sp_data = download_batch(sp_tickers, START_DATE, END_DATE)
    if not sp_data.empty:
        all_parts.append(sp_data)

    # Final save
    prices = pd.concat(all_parts, ignore_index=True)
    prices = prices.drop_duplicates(subset=["date", "symbol"]).sort_values(["symbol", "date"])
    prices.to_parquet(RAW_PRICES_PATH, index=False)

    n_syms = prices["symbol"].nunique()
    log.info(f"Prices saved: {len(prices):,} rows, {n_syms:,} symbols → {RAW_PRICES_PATH}")
    return prices


# ══════════════════════════════════════════════════════════════════════════════
# STEP 2: Compute forward returns
# ══════════════════════════════════════════════════════════════════════════════

def nearest_trading_close(prices_sym: pd.Series, target_date: pd.Timestamp, look_forward: bool = True) -> float:
    """
    Get closing price nearest to target_date.
    If look_forward=True, take first available date >= target_date (for forward returns).
    If look_forward=False, take last available date <= target_date (for entry price).
    """
    if look_forward:
        candidates = prices_sym.index[prices_sym.index >= target_date]
    else:
        candidates = prices_sym.index[prices_sym.index <= target_date]
    if len(candidates) == 0:
        return np.nan
    return prices_sym.loc[candidates[0] if look_forward else candidates[-1]]


def compute_forward_returns(prices: pd.DataFrame, forward_days: list) -> pd.DataFrame:
    """
    For each (symbol, date) pair in prices, compute forward returns.
    Returns a DataFrame indexed by (symbol, date) with columns like:
        fwd_ret_30d, fwd_ret_90d
    """
    log.info("Computing forward returns for all (symbol, date) pairs...")

    prices = prices.sort_values(["symbol", "date"])
    prices["date"] = pd.to_datetime(prices["date"])

    results = []
    symbols = prices["symbol"].unique()

    for i, sym in enumerate(symbols):
        if i % 200 == 0:
            log.info(f"  Forward returns: {i}/{len(symbols)} symbols")

        sdf = prices[prices["symbol"] == sym].set_index("date")["close"].sort_index()
        if len(sdf) < 5:
            continue

        for date in sdf.index:
            row = {"symbol": sym, "date": date}
            entry_price = sdf.loc[date]
            if entry_price <= 0 or np.isnan(entry_price):
                continue

            for fd in forward_days:
                fwd_date = date + timedelta(days=fd)
                fwd_price = nearest_trading_close(sdf, fwd_date, look_forward=True)
                row[f"fwd_ret_{fd}d"] = (
                    (fwd_price - entry_price) / entry_price
                    if not np.isnan(fwd_price) else np.nan
                )
            results.append(row)

    fwd_df = pd.DataFrame(results)
    log.info(f"Forward returns computed: {len(fwd_df):,} rows")
    return fwd_df


def compute_sp500_returns(prices: pd.DataFrame, forward_days: list) -> pd.DataFrame:
    """Compute S&P500 forward returns for every date in the price table."""
    sp = prices[prices["symbol"] == "^GSPC"].set_index("date")["close"].sort_index()
    rows = []
    for date in sp.index:
        row = {"date": date}
        entry = sp.loc[date]
        if entry <= 0:
            continue
        for fd in forward_days:
            fwd_date = date + timedelta(days=fd)
            fwd_price = nearest_trading_close(sp, fwd_date, look_forward=True)
            row[f"sp500_fwd_ret_{fd}d"] = (
                (fwd_price - entry) / entry if not np.isnan(fwd_price) else np.nan
            )
        rows.append(row)
    sp_fwd = pd.DataFrame(rows)
    log.info(f"S&P500 forward returns: {len(sp_fwd):,} dates")
    return sp_fwd


# ══════════════════════════════════════════════════════════════════════════════
# STEP 3: Build labels and merge onto signals
# ══════════════════════════════════════════════════════════════════════════════

def build_labels(signals: pd.DataFrame, prices: pd.DataFrame, forward_days: list) -> pd.DataFrame:
    """
    For each signal (symbol, date):
        1. Find stock price at signal date (entry) — nearest trading day on or before.
        2. Find stock price at signal_date + Nd (exit) — nearest trading day on or after.
        3. Same for S&P500.
        4. label_Nd = 1 if stock_excess_return > 0 else 0.

    Strategy: build a price pivot (date × symbol), then vectorized index lookups.
    This avoids merge_asof per-symbol sorting issues and is fast for 2870 tickers.
    """
    log.info("Building labels via price pivot approach...")

    prices = prices.copy()
    prices["date"] = pd.to_datetime(prices["date"])
    signals = signals.copy()
    signals["date"] = pd.to_datetime(signals["date"])

    # ── Build price pivot: rows=trading days, cols=symbols ───────────────────
    log.info("  Building price pivot...")
    pivot = (
        prices.sort_values("date")
        .drop_duplicates(subset=["date", "symbol"])
        .pivot(index="date", columns="symbol", values="close")
        .sort_index()
    )
    log.info(f"  Pivot shape: {pivot.shape}  ({pivot.index.min().date()} → {pivot.index.max().date()})")

    # Separate S&P500 series
    if "^GSPC" not in pivot.columns:
        log.error("^GSPC not found in prices. Cannot compute labels.")
        return signals
    sp_series = pivot["^GSPC"].dropna()

    def lookup_price(series: pd.Series, target_date: pd.Timestamp, direction: str) -> float:
        """Get nearest price before (backward) or after (forward) target_date."""
        if direction == "backward":
            candidates = series.index[series.index <= target_date]
            if len(candidates) == 0:
                return np.nan
            idx = candidates[-1]
        else:  # forward
            candidates = series.index[series.index >= target_date]
            if len(candidates) == 0:
                return np.nan
            idx = candidates[0]
        val = series.loc[idx]
        return float(val) if not pd.isna(val) else np.nan

    # ── Vectorized forward return computation ─────────────────────────────────
    # Pre-compute S&P500 returns for all unique signal dates so we don't
    # re-lookup the same date thousands of times across different symbols.
    unique_dates = signals["date"].drop_duplicates().sort_values()
    log.info(f"  Unique signal dates: {len(unique_dates):,}")

    for fd in forward_days:
        log.info(f"  Computing {fd}d labels for {len(signals):,} signals...")

        # Build S&P500 return lookup: one dict per unique signal date
        sp_entry_lookup: dict = {}
        sp_exit_lookup:  dict = {}
        for dt in unique_dates:
            sp_entry_lookup[dt] = lookup_price(sp_series, dt, "backward")
            sp_exit_lookup[dt]  = lookup_price(sp_series, dt + timedelta(days=fd), "forward")

        # Compute per-symbol in vectorized fashion
        sym_groups = signals.groupby("symbol")
        stock_ret_rows = []

        for sym, grp in sym_groups:
            if sym not in pivot.columns:
                # Delisted or not downloaded — labels remain NaN
                stock_ret_rows.append(
                    pd.DataFrame({"symbol": sym, "date": grp["date"], f"entry_{fd}d": np.nan, f"exit_{fd}d": np.nan})
                )
                continue

            s = pivot[sym].dropna().sort_index()
            if len(s) < 5:
                stock_ret_rows.append(
                    pd.DataFrame({"symbol": sym, "date": grp["date"], f"entry_{fd}d": np.nan, f"exit_{fd}d": np.nan})
                )
                continue

            # Vectorized: align signal dates to price index
            # Entry: last available price on or before signal date
            entry_dates = pd.DatetimeIndex(grp["date"])
            # Use searchsorted for speed
            entry_pos = s.index.searchsorted(entry_dates, side="right") - 1
            valid_entry = entry_pos >= 0
            entry_prices = np.where(valid_entry, s.iloc[entry_pos.clip(0)].values, np.nan)

            # Exit: first available price on or after signal_date + fd
            exit_target = entry_dates + pd.Timedelta(days=fd)
            exit_pos = s.index.searchsorted(exit_target, side="left")
            valid_exit = exit_pos < len(s)
            exit_prices = np.where(valid_exit, s.iloc[exit_pos.clip(0, len(s) - 1)].values, np.nan)

            stock_ret_rows.append(pd.DataFrame({
                "symbol": sym,
                "date": grp["date"].values,
                f"entry_{fd}d": entry_prices,
                f"exit_{fd}d": exit_prices,
            }))

        prices_df = pd.concat(stock_ret_rows, ignore_index=True)

        # Merge back onto signals
        signals = signals.merge(prices_df, on=["symbol", "date"], how="left")

        # Compute returns
        signals[f"stock_return_{fd}d"] = (
            (signals[f"exit_{fd}d"] - signals[f"entry_{fd}d"]) / signals[f"entry_{fd}d"]
        )
        signals[f"sp500_entry_{fd}d"] = signals["date"].map(sp_entry_lookup)
        signals[f"sp500_exit_{fd}d"]  = signals["date"].map(sp_exit_lookup)
        signals[f"sp500_return_{fd}d"] = (
            (signals[f"sp500_exit_{fd}d"] - signals[f"sp500_entry_{fd}d"]) / signals[f"sp500_entry_{fd}d"]
        )
        signals[f"excess_return_{fd}d"] = signals[f"stock_return_{fd}d"] - signals[f"sp500_return_{fd}d"]
        signals[f"label_{fd}d"] = np.where(
            signals[f"excess_return_{fd}d"].notna(),
            (signals[f"excess_return_{fd}d"] > 0).astype(float),
            np.nan,
        )

        # Drop intermediate price columns (keep only returns + labels)
        signals.drop(columns=[f"entry_{fd}d", f"exit_{fd}d",
                               f"sp500_entry_{fd}d", f"sp500_exit_{fd}d"], inplace=True)

        total   = len(signals)
        labeled = signals[f"label_{fd}d"].notna().sum()
        pos     = (signals[f"label_{fd}d"] == 1).sum()
        log.info(
            f"  label_{fd}d: {labeled:,}/{total:,} labeled ({labeled/total*100:.1f}%)"
            f" | outperform rate: {pos/labeled*100:.1f}%"
        )

    return signals


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Fetch prices and compute ML labels.")
    parser.add_argument(
        "--only-label", action="store_true",
        help="Skip download; use existing all_stock_prices.parquet to compute labels only."
    )
    parser.add_argument(
        "--batch-size", type=int, default=BATCH_SIZE,
        help=f"Tickers per yfinance batch (default: {BATCH_SIZE})"
    )
    args = parser.parse_args()

    log.info("=" * 60)
    log.info("fetch_and_label.py — Insider Feed ML Pipeline")
    log.info("=" * 60)

    # ── Load insider data to get ticker list ──────────────────────────────────
    log.info("Loading insider data to extract ticker list...")
    raw_df = pd.read_parquet(DATA_DIR / "ready_for_feature_engineering.parquet")
    raw_df = raw_df[
        (raw_df["trans_date"] >= "2011-01-01") &
        (raw_df["trans_date"] <= "2025-01-01")
    ]
    tickers = sorted(raw_df["issuertradingsymbol"].unique().tolist())
    log.info(f"Unique tickers to fetch: {len(tickers)}")

    # ── Step 1: Download prices ───────────────────────────────────────────────
    if args.only_label:
        if not RAW_PRICES_PATH.exists():
            log.error(f"--only-label set but {RAW_PRICES_PATH} not found. Run without flag first.")
            sys.exit(1)
        log.info(f"Loading existing prices from {RAW_PRICES_PATH}")
        prices = pd.read_parquet(RAW_PRICES_PATH)
    else:
        prices = download_all_prices(tickers)

    n_syms  = prices["symbol"].nunique()
    n_rows  = len(prices)
    date_rng = f"{prices['date'].min().date()} → {prices['date'].max().date()}"
    log.info(f"Prices loaded: {n_rows:,} rows | {n_syms:,} symbols | {date_rng}")

    # ── Step 2: Load signal table ─────────────────────────────────────────────
    if not SIGNALS_IN_PATH.exists():
        log.error(
            f"Signal table not found at {SIGNALS_IN_PATH}. "
            "Run notebooks/feature_engineering_v2.ipynb first."
        )
        sys.exit(1)

    log.info(f"Loading signal table from {SIGNALS_IN_PATH}")
    signals = pd.read_parquet(SIGNALS_IN_PATH)
    log.info(f"Signal table: {len(signals):,} rows | {signals.shape[1]} columns")

    # ── Step 3: Build labels ──────────────────────────────────────────────────
    signals = build_labels(signals, prices, forward_days=FORWARD_DAYS)

    # ── Save ──────────────────────────────────────────────────────────────────
    signals.replace([np.inf, -np.inf], np.nan, inplace=True)
    signals.to_parquet(SIGNALS_OUT_PATH, index=False)
    log.info(f"Labeled signals saved → {SIGNALS_OUT_PATH}")
    log.info(f"Final shape: {signals.shape}")

    # Print label distribution summary
    print("\n" + "=" * 50)
    print("LABEL SUMMARY")
    print("=" * 50)
    for fd in FORWARD_DAYS:
        col = f"label_{fd}d"
        total    = len(signals)
        labeled  = signals[col].notna().sum()
        positive = (signals[col] == 1).sum()
        print(
            f"label_{fd}d : {labeled:>7,}/{total:,} labeled "
            f"({labeled/total*100:.1f}%)  |  "
            f"outperform rate = {positive/labeled*100:.1f}%"
        )
    print("=" * 50)
    print(f"\nOutput: {SIGNALS_OUT_PATH}")
    print(f"Log   : {log_file}")


if __name__ == "__main__":
    main()
