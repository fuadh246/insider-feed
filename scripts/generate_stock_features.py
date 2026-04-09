"""
Generate stock-context features for each insider event.

For each (symbol, event_date):
  - Volatility (30d, 60d std dev of daily returns)
  - Momentum (1M, 3M trailing returns)
  - Average daily volume (30d)
  - Relative strength vs S&P 500 (30d, 90d)
  - Sector / Industry (from yfinance info)

Usage:
    python -m scripts.generate_stock_features --prices data/prices/stock_prices.parquet --events data/processed/labeled_events.parquet
"""

import os
import sys
import argparse
import time
import pandas as pd
import numpy as np
import yfinance as yf
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.custom_logging import get_logger

logger = get_logger("generate_stock_features", "generate_stock_features.log")

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')


def load_prices(prices_path: str) -> pd.DataFrame:
    df = pd.read_parquet(prices_path)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(['symbol', 'date'])
    return df


def load_events(events_path: str) -> pd.DataFrame:
    df = pd.read_parquet(events_path)
    df['event_date'] = pd.to_datetime(df['event_date'])
    return df


def compute_daily_returns(prices_df: pd.DataFrame) -> dict:
    """Pre-compute daily returns for each symbol. Returns dict: symbol -> DataFrame with 'date', 'close', 'daily_return'."""
    returns_dict = {}
    for sym, grp in prices_df.groupby('symbol'):
        grp = grp.sort_values('date').copy()
        grp['daily_return'] = grp['close'].pct_change()
        returns_dict[sym] = grp[['date', 'close', 'volume', 'daily_return']].set_index('date')
    return returns_dict


def fetch_sector_info(symbols: list, cache_path: str = None) -> dict:
    """
    Fetch sector/industry for each symbol using yfinance.
    Caches results to avoid repeated API calls.
    """
    if cache_path and os.path.exists(cache_path):
        cached = pd.read_parquet(cache_path)
        info_dict = dict(zip(cached['symbol'], zip(cached['sector'], cached['industry'])))
        logger.info(f"Loaded sector info from cache: {len(info_dict)} symbols")
        # Only fetch missing symbols
        missing = [s for s in symbols if s not in info_dict]
        if not missing:
            return info_dict
        logger.info(f"Fetching sector info for {len(missing)} uncached symbols")
    else:
        info_dict = {}
        missing = symbols

    for i, sym in enumerate(missing):
        try:
            ticker = yf.Ticker(sym)
            info = ticker.info
            sector = info.get('sector', 'Unknown')
            industry = info.get('industry', 'Unknown')
            info_dict[sym] = (sector, industry)
        except Exception:
            info_dict[sym] = ('Unknown', 'Unknown')

        if (i + 1) % 100 == 0:
            logger.info(f"Fetched sector info: {i + 1}/{len(missing)}")
            time.sleep(0.5)

    # Save cache
    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        cache_df = pd.DataFrame([
            {'symbol': s, 'sector': v[0], 'industry': v[1]}
            for s, v in info_dict.items()
        ])
        cache_df.to_parquet(cache_path, index=False)
        logger.info(f"Cached sector info for {len(info_dict)} symbols")

    return info_dict


def generate_stock_features(events_df: pd.DataFrame,
                            prices_df: pd.DataFrame,
                            sector_info: dict) -> pd.DataFrame:
    """
    For each event row, compute stock-context features using price history.
    """
    returns_dict = compute_daily_returns(prices_df)
    sp500_returns = returns_dict.get('^GSPC', pd.DataFrame())

    results = []
    total = len(events_df)

    for idx, row in events_df.iterrows():
        symbol = row['symbol']
        event_date = pd.Timestamp(row['event_date'])
        result = row.to_dict()

        stock_data = returns_dict.get(symbol, pd.DataFrame())
        if stock_data.empty:
            results.append(result)
            continue

        # Get data up to event_date (no look-ahead)
        hist = stock_data[stock_data.index <= event_date]
        if len(hist) < 5:
            results.append(result)
            continue

        # --- Volatility ---
        for window in [30, 60]:
            window_data = hist.tail(window)
            if len(window_data) >= 10:
                result[f'volatility_{window}d'] = window_data['daily_return'].std()
            else:
                result[f'volatility_{window}d'] = np.nan

        # --- Momentum (trailing returns) ---
        for days, label in [(21, '1m'), (63, '3m')]:
            if len(hist) >= days:
                price_now = hist['close'].iloc[-1]
                price_past = hist['close'].iloc[-days]
                if price_past > 0:
                    result[f'momentum_{label}'] = (price_now - price_past) / price_past
                else:
                    result[f'momentum_{label}'] = np.nan
            else:
                result[f'momentum_{label}'] = np.nan

        # --- Average daily volume (30d) ---
        vol_30 = hist.tail(30)
        if len(vol_30) >= 10:
            result['avg_daily_volume_30d'] = vol_30['volume'].mean()
        else:
            result['avg_daily_volume_30d'] = np.nan

        # --- Relative strength vs S&P 500 ---
        if not sp500_returns.empty:
            sp_hist = sp500_returns[sp500_returns.index <= event_date]
            for days, label in [(30, '30d'), (90, '90d')]:
                if len(hist) >= days and len(sp_hist) >= days:
                    stock_ret = (hist['close'].iloc[-1] / hist['close'].iloc[-days]) - 1
                    sp_ret = (sp_hist['close'].iloc[-1] / sp_hist['close'].iloc[-days]) - 1
                    if sp_ret != 0:
                        result[f'rel_strength_{label}'] = stock_ret / sp_ret
                    else:
                        result[f'rel_strength_{label}'] = np.nan
                else:
                    result[f'rel_strength_{label}'] = np.nan

        # --- Sector / Industry ---
        sector, industry = sector_info.get(symbol, ('Unknown', 'Unknown'))
        result['sector'] = sector
        result['industry'] = industry

        results.append(result)

        if (idx + 1) % 5000 == 0:
            logger.info(f"Processed {idx + 1}/{total} events")

    features_df = pd.DataFrame(results)
    logger.info(f"Generated stock features for {len(features_df):,} events")
    return features_df


def main():
    parser = argparse.ArgumentParser(description='Generate stock-context features')
    parser.add_argument('--prices', type=str,
                        default=os.path.join(DATA_DIR, 'prices', 'stock_prices.parquet'))
    parser.add_argument('--events', type=str,
                        default=os.path.join(DATA_DIR, 'processed', 'labeled_events.parquet'))
    parser.add_argument('--output', type=str, default=None)
    parser.add_argument('--skip-sectors', action='store_true',
                        help='Skip fetching sector info (slow API calls)')
    args = parser.parse_args()

    logger.info("Starting stock feature generation")

    prices_df = load_prices(args.prices)
    events_df = load_events(args.events)

    # Fetch sector info
    if args.skip_sectors:
        sector_info = {}
        logger.info("Skipping sector info (--skip-sectors)")
    else:
        symbols = events_df['symbol'].unique().tolist()
        cache_path = os.path.join(DATA_DIR, 'cache', 'sector_info.parquet')
        sector_info = fetch_sector_info(symbols, cache_path)

    # Generate features
    features_df = generate_stock_features(events_df, prices_df, sector_info)

    # Save
    if args.output is None:
        os.makedirs(os.path.join(DATA_DIR, 'processed'), exist_ok=True)
        args.output = os.path.join(DATA_DIR, 'processed', 'events_with_stock_features.parquet')

    features_df.to_parquet(args.output, index=False)
    logger.info(f"Saved to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
