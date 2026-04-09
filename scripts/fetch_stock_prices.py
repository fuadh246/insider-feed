"""
Fetch daily OHLCV stock price data from Yahoo Finance for all tickers
in the insider trading dataset, plus the S&P 500 index (^GSPC).

Usage:
    python -m scripts.fetch_stock_prices --source s3
    python -m scripts.fetch_stock_prices --source db
    python -m scripts.fetch_stock_prices --symbols AAPL MSFT TSLA
"""

import os
import sys
import argparse
import time
import boto3
import pandas as pd
import yfinance as yf
from io import BytesIO
from datetime import datetime, timedelta
from dotenv import load_dotenv

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.custom_logging import get_logger
from utils.db import get_postgres_engine

load_dotenv()
logger = get_logger("fetch_stock_prices", "fetch_stock_prices.log")

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
PRICES_DIR = os.path.join(DATA_DIR, 'prices')


def get_symbols_from_s3() -> list:
    """Load unique ticker symbols from the S3 insider trading dataset."""
    aws_access_key_id = os.getenv("aws_access_key_id")
    aws_secret_access_key = os.getenv("aws_secret_access_key")
    region_name = os.getenv("region_name")
    bucket_name = os.getenv("bucket_name")
    file_key = os.getenv("file_key")

    s3 = boto3.client(
        's3',
        aws_access_key_id=aws_access_key_id,
        aws_secret_access_key=aws_secret_access_key,
        region_name=region_name
    )
    obj = s3.get_object(Bucket=bucket_name, Key=file_key)
    df = pd.read_parquet(BytesIO(obj['Body'].read()), columns=['issuertradingsymbol'])
    symbols = df['issuertradingsymbol'].dropna().unique().tolist()
    logger.info(f"Loaded {len(symbols)} unique symbols from S3")
    return symbols


def get_symbols_from_db() -> list:
    """Load unique ticker symbols from the local PostgreSQL filing_table."""
    engine = get_postgres_engine()
    query = "SELECT DISTINCT issuer_symbol FROM filing_table WHERE issuer_symbol IS NOT NULL"
    df = pd.read_sql(query, engine)
    engine.dispose()
    symbols = df['issuer_symbol'].tolist()
    logger.info(f"Loaded {len(symbols)} unique symbols from database")
    return symbols


def fetch_prices_for_symbols(symbols: list,
                             start_date: str = "2010-01-01",
                             end_date: str = None,
                             batch_size: int = 50) -> pd.DataFrame:
    """
    Fetch daily OHLCV data for a list of symbols using yfinance.
    Processes in batches to avoid rate limits.
    Always includes ^GSPC (S&P 500) for benchmarking.
    """
    if end_date is None:
        end_date = datetime.now().strftime("%Y-%m-%d")

    # Always include S&P 500
    if "^GSPC" not in symbols:
        symbols = ["^GSPC"] + symbols

    total = len(symbols)
    all_data = []
    failed_symbols = []

    logger.info(f"Fetching prices for {total} symbols from {start_date} to {end_date}")

    for i in range(0, total, batch_size):
        batch = symbols[i:i + batch_size]
        batch_num = i // batch_size + 1
        total_batches = (total + batch_size - 1) // batch_size
        logger.info(f"Batch {batch_num}/{total_batches}: {len(batch)} symbols")

        ticker_str = " ".join(batch)
        try:
            data = yf.download(
                ticker_str,
                start=start_date,
                end=end_date,
                group_by='ticker',
                auto_adjust=True,
                threads=True
            )

            if data.empty:
                logger.warning(f"No data returned for batch {batch_num}")
                failed_symbols.extend(batch)
                continue

            # yf.download returns multi-level columns when multiple tickers
            if len(batch) == 1:
                sym = batch[0]
                data.columns = pd.MultiIndex.from_product([[sym], data.columns])

            for sym in batch:
                try:
                    if sym in data.columns.get_level_values(0):
                        sym_data = data[sym].dropna(how='all').copy()
                        if not sym_data.empty:
                            sym_data['symbol'] = sym
                            sym_data = sym_data.reset_index()
                            sym_data.columns = [c.lower() if isinstance(c, str) else c for c in sym_data.columns]
                            all_data.append(sym_data)
                    else:
                        failed_symbols.append(sym)
                except Exception:
                    failed_symbols.append(sym)

        except Exception as e:
            logger.error(f"Batch {batch_num} failed: {e}")
            failed_symbols.extend(batch)

        # Rate limiting
        if i + batch_size < total:
            time.sleep(1)

    if not all_data:
        logger.error("No price data fetched at all")
        return pd.DataFrame()

    prices_df = pd.concat(all_data, ignore_index=True)

    # Standardize column names
    col_rename = {}
    for col in prices_df.columns:
        lower = col.lower()
        if lower == 'date':
            col_rename[col] = 'date'
        elif lower in ('open', 'high', 'low', 'close', 'volume', 'symbol'):
            col_rename[col] = lower
    prices_df = prices_df.rename(columns=col_rename)

    # Keep only the columns we need
    keep_cols = ['date', 'symbol', 'open', 'high', 'low', 'close', 'volume']
    prices_df = prices_df[[c for c in keep_cols if c in prices_df.columns]]
    prices_df['date'] = pd.to_datetime(prices_df['date'])

    logger.info(f"Fetched {len(prices_df):,} price records for {prices_df['symbol'].nunique()} symbols")
    if failed_symbols:
        logger.warning(f"{len(failed_symbols)} symbols failed: {failed_symbols[:20]}{'...' if len(failed_symbols) > 20 else ''}")

    return prices_df


def save_prices(prices_df: pd.DataFrame, output_path: str = None):
    """Save price data as parquet."""
    if output_path is None:
        os.makedirs(PRICES_DIR, exist_ok=True)
        output_path = os.path.join(PRICES_DIR, "stock_prices.parquet")

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    prices_df.to_parquet(output_path, index=False)
    size_mb = os.path.getsize(output_path) / (1024 ** 2)
    logger.info(f"Saved prices to {output_path} ({size_mb:.1f} MB)")
    return output_path


def main():
    parser = argparse.ArgumentParser(description='Fetch stock prices from Yahoo Finance')
    parser.add_argument('--source', choices=['s3', 'db'], default='db',
                        help='Source of ticker symbols (s3 or db)')
    parser.add_argument('--symbols', nargs='+', default=None,
                        help='Specific symbols to fetch (overrides --source)')
    parser.add_argument('--start', type=str, default='2010-01-01',
                        help='Start date (YYYY-MM-DD)')
    parser.add_argument('--end', type=str, default=None,
                        help='End date (YYYY-MM-DD), defaults to today')
    parser.add_argument('--output', type=str, default=None,
                        help='Output parquet file path')
    args = parser.parse_args()

    logger.info("Starting stock price fetcher")

    if args.symbols:
        symbols = args.symbols
        logger.info(f"Using {len(symbols)} symbols from command line")
    elif args.source == 's3':
        symbols = get_symbols_from_s3()
    else:
        symbols = get_symbols_from_db()

    prices_df = fetch_prices_for_symbols(symbols, start_date=args.start, end_date=args.end)

    if prices_df.empty:
        logger.error("No data fetched. Exiting.")
        return 1

    save_prices(prices_df, args.output)

    logger.info(f"Done. {len(prices_df):,} records, {prices_df['symbol'].nunique()} symbols, "
                f"{prices_df['date'].min().date()} to {prices_df['date'].max().date()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
