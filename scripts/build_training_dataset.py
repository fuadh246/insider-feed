"""
Build the final ML-ready training dataset by merging:
  1. Insider activity features (from generate_insider_features.py)
  2. Labeled events with stock + market features (from prior pipeline steps)

Also optionally merges with pre-computed insider features from S3 if available.

The output is a single parquet file with:
  - One row per (symbol, event_date)
  - All insider activity features (rolling 30/60/90d)
  - Stock context features (volatility, momentum, volume, sector)
  - Market environment features (S&P returns, volatility, trend)
  - Forward returns and binary labels (30d, 60d, 90d)

Usage:
    python -m scripts.build_training_dataset
    python -m scripts.build_training_dataset --insider-features data/insider_features.parquet --events data/processed/events_with_all_features.parquet
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.custom_logging import get_logger

logger = get_logger("build_training_dataset", "build_training_dataset.log")

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')


def load_insider_features(path: str) -> pd.DataFrame:
    """Load pre-computed insider activity features."""
    df = pd.read_parquet(path)
    df['date'] = pd.to_datetime(df['date'])
    logger.info(f"Loaded insider features: {df.shape} ({df['symbol'].nunique()} symbols)")
    return df


def load_events_with_features(path: str) -> pd.DataFrame:
    """Load labeled events with stock + market features."""
    df = pd.read_parquet(path)
    df['event_date'] = pd.to_datetime(df['event_date'])
    logger.info(f"Loaded events: {df.shape}")
    return df


def merge_insider_features(events_df: pd.DataFrame,
                           insider_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge insider activity features onto events by matching
    (symbol, event_date) with the closest available (symbol, date)
    in insider features (on or before event_date).
    """
    # For each event, find the insider feature row for same symbol on or before event_date
    insider_df = insider_df.sort_values(['symbol', 'date'])

    merged_rows = []
    insider_cols = [c for c in insider_df.columns if c not in ('symbol', 'date')]

    for symbol, group in events_df.groupby('symbol'):
        sym_insider = insider_df[insider_df['symbol'] == symbol]
        if sym_insider.empty:
            # No insider features available, fill with NaN
            for _, row in group.iterrows():
                r = row.to_dict()
                for col in insider_cols:
                    r[col] = np.nan
                merged_rows.append(r)
            continue

        sym_insider_indexed = sym_insider.set_index('date')

        for _, row in group.iterrows():
            r = row.to_dict()
            event_date = row['event_date']

            # Find insider features on or before event_date
            mask = sym_insider_indexed.index <= event_date
            if mask.any():
                closest = sym_insider_indexed[mask].iloc[-1]
                for col in insider_cols:
                    r[col] = closest.get(col, np.nan)
            else:
                for col in insider_cols:
                    r[col] = np.nan

            merged_rows.append(r)

    merged_df = pd.DataFrame(merged_rows)
    logger.info(f"Merged dataset: {merged_df.shape}")
    return merged_df


def clean_training_data(df: pd.DataFrame, target_horizon: int = 90) -> pd.DataFrame:
    """
    Clean and prepare the final training dataset:
    - Drop rows missing the target label
    - Handle infinite values
    - Drop identifier columns not useful for ML
    """
    target_col = f'label_{target_horizon}d'

    # Drop rows without labels
    before = len(df)
    df = df.dropna(subset=[target_col])
    logger.info(f"Dropped {before - len(df)} rows without {target_col} (kept {len(df)})")

    # Replace inf/-inf with NaN
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    df[numeric_cols] = df[numeric_cols].replace([np.inf, -np.inf], np.nan)

    # Identify feature columns vs metadata
    id_cols = ['symbol', 'event_date', 'issuer_name', 'owner_cik', 'owner_name']
    label_cols = [c for c in df.columns if c.startswith('label_') or c.startswith('stock_return_') or c.startswith('sp500_return_')]
    feature_cols = [c for c in df.columns if c not in id_cols + label_cols]

    logger.info(f"Feature columns: {len(feature_cols)}")
    logger.info(f"Label columns: {label_cols}")
    logger.info(f"ID columns (kept for reference): {id_cols}")

    # Summary stats
    label_dist = df[target_col].value_counts()
    logger.info(f"\nTarget distribution ({target_col}):")
    logger.info(f"  Outperform (1): {label_dist.get(1, 0)} ({label_dist.get(1, 0)/len(df)*100:.1f}%)")
    logger.info(f"  Underperform (0): {label_dist.get(0, 0)} ({label_dist.get(0, 0)/len(df)*100:.1f}%)")

    # Report missing values
    missing = df[feature_cols].isnull().sum()
    high_missing = missing[missing > len(df) * 0.5]
    if len(high_missing) > 0:
        logger.warning(f"Features with >50% missing: {dict(high_missing)}")

    return df


def main():
    parser = argparse.ArgumentParser(description='Build ML-ready training dataset')
    parser.add_argument('--insider-features', type=str, default=None,
                        help='Path to insider activity features parquet')
    parser.add_argument('--events', type=str,
                        default=os.path.join(DATA_DIR, 'processed', 'events_with_all_features.parquet'),
                        help='Path to labeled events with stock + market features')
    parser.add_argument('--target-horizon', type=int, default=90, choices=[30, 60, 90],
                        help='Target label horizon in days (default: 90)')
    parser.add_argument('--output', type=str, default=None)
    args = parser.parse_args()

    logger.info("Building training dataset")

    # Load events
    events_df = load_events_with_features(args.events)

    # Merge insider features if available
    if args.insider_features:
        insider_df = load_insider_features(args.insider_features)
        training_df = merge_insider_features(events_df, insider_df)
    else:
        training_df = events_df
        logger.info("No insider features file provided — using events only")

    # Clean
    training_df = clean_training_data(training_df, target_horizon=args.target_horizon)

    # Save
    if args.output is None:
        os.makedirs(os.path.join(DATA_DIR, 'training'), exist_ok=True)
        args.output = os.path.join(DATA_DIR, 'training', 'training_dataset.parquet')

    training_df.to_parquet(args.output, index=False)
    size_mb = os.path.getsize(args.output) / (1024 ** 2)
    logger.info(f"Saved training dataset: {training_df.shape[0]:,} rows x {training_df.shape[1]} columns ({size_mb:.1f} MB)")
    logger.info(f"Output: {args.output}")

    # Print summary
    print("\n" + "=" * 60)
    print("TRAINING DATASET SUMMARY")
    print("=" * 60)
    print(f"Rows:    {training_df.shape[0]:,}")
    print(f"Columns: {training_df.shape[1]}")
    print(f"Symbols: {training_df['symbol'].nunique()}")
    print(f"Date range: {training_df['event_date'].min().date()} to {training_df['event_date'].max().date()}")
    target_col = f"label_{args.target_horizon}d"
    print(f"Target ({target_col}):")
    print(f"  Outperform:   {(training_df[target_col] == 1).sum():,} ({(training_df[target_col] == 1).mean()*100:.1f}%)")
    print(f"  Underperform: {(training_df[target_col] == 0).sum():,} ({(training_df[target_col] == 0).mean()*100:.1f}%)")
    print(f"Output: {args.output}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
