"""
Generate binary labels for the insider trading ML model.

For each insider BUY event, compute:
  - Stock forward return (30, 60, 90 days)
  - S&P 500 forward return (same horizons)
  - Label = 1 if stock outperformed S&P 500, else 0

Filters:
  - Only buy transactions (transaction_code = 'P')
  - Exclude penny stocks (price < $5)

Usage:
    python -m scripts.generate_labels --prices data/prices/stock_prices.parquet --trades data/insider_features.parquet
    python -m scripts.generate_labels --trades-source db
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
from datetime import datetime

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.custom_logging import get_logger
from utils.db import get_postgres_engine

logger = get_logger("generate_labels", "generate_labels.log")

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
HORIZONS = [30, 60, 90]


def load_trades_from_db() -> pd.DataFrame:
    """Load insider trades from PostgreSQL filing_table."""
    engine = get_postgres_engine()
    query = """
        SELECT filed_date, issuer_symbol, issuer_name, owner_cik, owner_name,
               transaction_date, transaction_code, transaction_shares,
               transaction_price_per_share, shares_after_transaction
        FROM filing_table
        WHERE issuer_symbol IS NOT NULL
          AND transaction_date IS NOT NULL
    """
    df = pd.read_sql(query, engine)
    engine.dispose()
    logger.info(f"Loaded {len(df):,} trades from database")
    return df


def load_trades_from_parquet(path: str) -> pd.DataFrame:
    """Load insider trades from a parquet file."""
    df = pd.read_parquet(path)
    logger.info(f"Loaded {len(df):,} trades from {path}")
    return df


def load_prices(prices_path: str) -> pd.DataFrame:
    """Load stock price data."""
    df = pd.read_parquet(prices_path)
    df['date'] = pd.to_datetime(df['date'])
    logger.info(f"Loaded {len(df):,} price records for {df['symbol'].nunique()} symbols")
    return df


def filter_buy_events(trades_df: pd.DataFrame) -> pd.DataFrame:
    """
    Filter to only insider BUY events.
    transaction_code 'P' = open-market purchase.
    Exclude penny stocks (price < $5).
    """
    # Standardize column names
    col_map = {}
    for col in trades_df.columns:
        lower = col.lower()
        if 'symbol' in lower:
            col_map[col] = 'symbol'
        elif col == 'transaction_code':
            col_map[col] = 'transaction_code'
        elif col == 'transaction_date':
            col_map[col] = 'transaction_date'
        elif col == 'transaction_price_per_share':
            col_map[col] = 'price_per_share'
        elif col == 'transaction_shares':
            col_map[col] = 'shares'
        elif col == 'filed_date':
            col_map[col] = 'filed_date'
        elif col == 'owner_cik':
            col_map[col] = 'owner_cik'
        elif col == 'owner_name':
            col_map[col] = 'owner_name'
        elif col == 'issuer_name':
            col_map[col] = 'issuer_name'

    trades_df = trades_df.rename(columns=col_map)

    # Filter buys only (transaction_code 'P' = purchase)
    buys = trades_df[trades_df['transaction_code'] == 'P'].copy()
    logger.info(f"Filtered to {len(buys):,} buy transactions (code='P')")

    # Convert price and filter penny stocks
    buys['price_per_share'] = pd.to_numeric(buys['price_per_share'], errors='coerce')
    buys = buys[buys['price_per_share'] >= 5.0]
    logger.info(f"After removing penny stocks (<$5): {len(buys):,} events")

    buys['transaction_date'] = pd.to_datetime(buys['transaction_date'])
    return buys


def aggregate_stock_level_events(buys_df: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate buy events to stock-level per day.
    One row per (symbol, date) with aggregated buy metrics.
    """
    buys_df['shares'] = pd.to_numeric(buys_df['shares'], errors='coerce').fillna(0)
    buys_df['total_value'] = buys_df['shares'] * buys_df['price_per_share']

    agg = buys_df.groupby(['symbol', 'transaction_date']).agg(
        total_buy_value=('total_value', 'sum'),
        total_buy_shares=('shares', 'sum'),
        avg_price=('price_per_share', 'mean'),
        num_unique_insiders=('owner_cik', 'nunique'),
        num_transactions=('shares', 'count'),
        issuer_name=('issuer_name', 'first'),
    ).reset_index()

    agg = agg.rename(columns={'transaction_date': 'event_date'})
    logger.info(f"Aggregated to {len(agg):,} stock-level events across {agg['symbol'].nunique()} symbols")
    return agg


def compute_forward_returns(events_df: pd.DataFrame,
                            prices_df: pd.DataFrame,
                            horizons: list = HORIZONS) -> pd.DataFrame:
    """
    For each event (symbol, event_date), compute forward returns
    for both the stock and the S&P 500 benchmark.
    """
    # Build price lookup: symbol -> date -> close
    prices_df = prices_df.sort_values(['symbol', 'date'])
    price_dict = {}
    for sym, grp in prices_df.groupby('symbol'):
        grp = grp.set_index('date')['close']
        price_dict[sym] = grp

    sp500_prices = price_dict.get('^GSPC', pd.Series(dtype=float))
    if sp500_prices.empty:
        logger.error("No S&P 500 (^GSPC) price data found!")
        return events_df

    results = []
    total = len(events_df)

    for idx, row in events_df.iterrows():
        symbol = row['symbol']
        event_date = pd.Timestamp(row['event_date'])
        result = row.to_dict()

        stock_prices = price_dict.get(symbol, pd.Series(dtype=float))
        if stock_prices.empty:
            continue

        # Find the closest trading day on or after event_date for the stock price
        stock_on_event = stock_prices[stock_prices.index >= event_date]
        sp500_on_event = sp500_prices[sp500_prices.index >= event_date]

        if stock_on_event.empty or sp500_on_event.empty:
            continue

        stock_price_t0 = stock_on_event.iloc[0]
        sp500_price_t0 = sp500_on_event.iloc[0]

        for h in horizons:
            future_date = event_date + pd.Timedelta(days=h)

            # Stock forward return
            stock_future = stock_prices[stock_prices.index >= future_date]
            if not stock_future.empty:
                stock_fwd_return = (stock_future.iloc[0] - stock_price_t0) / stock_price_t0
            else:
                stock_fwd_return = np.nan

            # S&P 500 forward return
            sp_future = sp500_prices[sp500_prices.index >= future_date]
            if not sp_future.empty:
                sp_fwd_return = (sp_future.iloc[0] - sp500_price_t0) / sp500_price_t0
            else:
                sp_fwd_return = np.nan

            result[f'stock_return_{h}d'] = stock_fwd_return
            result[f'sp500_return_{h}d'] = sp_fwd_return

            # Binary label: 1 if stock outperformed S&P
            if not np.isnan(stock_fwd_return) and not np.isnan(sp_fwd_return):
                result[f'label_{h}d'] = 1 if stock_fwd_return > sp_fwd_return else 0
            else:
                result[f'label_{h}d'] = np.nan

        results.append(result)

    labeled_df = pd.DataFrame(results)
    logger.info(f"Computed forward returns for {len(labeled_df):,} / {total} events")

    for h in horizons:
        col = f'label_{h}d'
        if col in labeled_df.columns:
            valid = labeled_df[col].notna().sum()
            positive = (labeled_df[col] == 1).sum()
            logger.info(f"  {h}d: {valid} valid labels, {positive} outperform ({positive/valid*100:.1f}%)" if valid > 0 else f"  {h}d: no valid labels")

    return labeled_df


def main():
    parser = argparse.ArgumentParser(description='Generate labels for insider trading ML model')
    parser.add_argument('--prices', type=str, default=os.path.join(DATA_DIR, 'prices', 'stock_prices.parquet'),
                        help='Path to stock prices parquet')
    parser.add_argument('--trades', type=str, default=None,
                        help='Path to trades parquet (optional, uses DB if not provided)')
    parser.add_argument('--trades-source', choices=['db', 'parquet'], default='db',
                        help='Source of insider trades')
    parser.add_argument('--output', type=str, default=None,
                        help='Output parquet path')
    args = parser.parse_args()

    logger.info("Starting label generation")

    # Load trades
    if args.trades:
        trades_df = load_trades_from_parquet(args.trades)
    else:
        trades_df = load_trades_from_db()

    # Load prices
    prices_df = load_prices(args.prices)

    # Filter to buys, exclude penny stocks
    buys_df = filter_buy_events(trades_df)

    # Aggregate to stock-level events
    events_df = aggregate_stock_level_events(buys_df)

    # Compute forward returns and labels
    labeled_df = compute_forward_returns(events_df, prices_df)

    # Save
    if args.output is None:
        os.makedirs(os.path.join(DATA_DIR, 'processed'), exist_ok=True)
        args.output = os.path.join(DATA_DIR, 'processed', 'labeled_events.parquet')

    labeled_df.to_parquet(args.output, index=False)
    logger.info(f"Saved labeled events to {args.output}")
    logger.info(f"Final dataset: {len(labeled_df):,} events, {labeled_df['symbol'].nunique()} symbols")

    return 0


if __name__ == "__main__":
    sys.exit(main())
