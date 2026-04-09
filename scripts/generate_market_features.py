"""
Generate market environment features for each insider event date.

For each event_date:
  - S&P 500 trailing returns (30d, 60d, 90d)
  - Market volatility (S&P 500 30d std dev)
  - Market trend indicator (above/below 200d moving average)

Usage:
    python -m scripts.generate_market_features --prices data/prices/stock_prices.parquet --events data/processed/events_with_stock_features.parquet
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.custom_logging import get_logger

logger = get_logger("generate_market_features", "generate_market_features.log")

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')


def load_sp500_prices(prices_path: str) -> pd.DataFrame:
    """Load only S&P 500 prices from the prices parquet."""
    df = pd.read_parquet(prices_path)
    df['date'] = pd.to_datetime(df['date'])
    sp = df[df['symbol'] == '^GSPC'].sort_values('date').copy()
    sp['daily_return'] = sp['close'].pct_change()
    logger.info(f"Loaded S&P 500 prices: {len(sp)} days, {sp['date'].min().date()} to {sp['date'].max().date()}")
    return sp.set_index('date')


def generate_market_features(events_df: pd.DataFrame,
                             sp500_df: pd.DataFrame) -> pd.DataFrame:
    """
    Add market environment features to each event row.
    """
    results = []
    total = len(events_df)

    # Pre-compute S&P 500 rolling metrics for efficiency
    sp_close = sp500_df['close']
    sp_return = sp500_df['daily_return']

    for idx, row in events_df.iterrows():
        event_date = pd.Timestamp(row['event_date'])
        result = row.to_dict()

        sp_hist = sp_close[sp_close.index <= event_date]
        sp_ret_hist = sp_return[sp_return.index <= event_date]

        if len(sp_hist) < 30:
            results.append(result)
            continue

        # --- S&P 500 trailing returns ---
        for days in [30, 60, 90]:
            if len(sp_hist) >= days:
                ret = (sp_hist.iloc[-1] / sp_hist.iloc[-days]) - 1
                result[f'sp500_trailing_{days}d'] = ret
            else:
                result[f'sp500_trailing_{days}d'] = np.nan

        # --- Market volatility (S&P 30d std dev of daily returns) ---
        recent_returns = sp_ret_hist.tail(30)
        if len(recent_returns) >= 20:
            result['market_volatility_30d'] = recent_returns.std()
        else:
            result['market_volatility_30d'] = np.nan

        # --- Market trend: price vs 200-day moving average ---
        if len(sp_hist) >= 200:
            ma_200 = sp_hist.tail(200).mean()
            current_price = sp_hist.iloc[-1]
            result['sp500_above_200dma'] = 1 if current_price > ma_200 else 0
            result['sp500_pct_from_200dma'] = (current_price - ma_200) / ma_200
        else:
            result['sp500_above_200dma'] = np.nan
            result['sp500_pct_from_200dma'] = np.nan

        # --- S&P 500 momentum (recent vs older half of 60d window) ---
        if len(sp_ret_hist) >= 60:
            recent_30 = sp_ret_hist.tail(30).sum()
            older_30 = sp_ret_hist.iloc[-60:-30].sum()
            result['market_momentum'] = recent_30 - older_30
        else:
            result['market_momentum'] = np.nan

        results.append(result)

        if (idx + 1) % 5000 == 0:
            logger.info(f"Processed {idx + 1}/{total} events")

    features_df = pd.DataFrame(results)
    logger.info(f"Generated market features for {len(features_df):,} events")
    return features_df


def main():
    parser = argparse.ArgumentParser(description='Generate market environment features')
    parser.add_argument('--prices', type=str,
                        default=os.path.join(DATA_DIR, 'prices', 'stock_prices.parquet'))
    parser.add_argument('--events', type=str,
                        default=os.path.join(DATA_DIR, 'processed', 'events_with_stock_features.parquet'))
    parser.add_argument('--output', type=str, default=None)
    args = parser.parse_args()

    logger.info("Starting market feature generation")

    sp500_df = load_sp500_prices(args.prices)
    events_df = pd.read_parquet(args.events)
    events_df['event_date'] = pd.to_datetime(events_df['event_date'])

    features_df = generate_market_features(events_df, sp500_df)

    if args.output is None:
        os.makedirs(os.path.join(DATA_DIR, 'processed'), exist_ok=True)
        args.output = os.path.join(DATA_DIR, 'processed', 'events_with_all_features.parquet')

    features_df.to_parquet(args.output, index=False)
    logger.info(f"Saved to {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
