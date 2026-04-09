"""
Daily prediction pipeline: generate ranked insider trading signals.

Workflow:
  1. Load latest insider trades (from DB or parquet)
  2. Fetch current stock prices
  3. Generate features for new events
  4. Run model inference → P(outperform S&P 500)
  5. Rank by conviction and output today's signals

Usage:
    python -m scripts.generate_feed
    python -m scripts.generate_feed --model data/models/xgboost_label_90d_*_model.joblib --threshold 0.6
"""

import os
import sys
import json
import glob
import argparse
import joblib
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import LabelEncoder

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.custom_logging import get_logger
from utils.db import get_postgres_engine

logger = get_logger("generate_feed", "generate_feed.log")

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
MODEL_DIR = os.path.join(DATA_DIR, 'models')


def load_latest_model(model_dir: str = MODEL_DIR, target: str = 'label_90d'):
    """Load the latest trained model, scaler, and metadata."""
    pattern = os.path.join(model_dir, f'*_{target}_*_metadata.json')
    files = sorted(glob.glob(pattern))
    if not files:
        raise FileNotFoundError(f"No models found matching {pattern}")

    meta_path = files[-1]
    with open(meta_path) as f:
        metadata = json.load(f)

    model = joblib.load(metadata['model_path'])
    scaler = joblib.load(metadata['scaler_path'])
    logger.info(f"Loaded model: {metadata['model_path']}")
    return model, scaler, metadata


def load_recent_trades(days: int = 7) -> pd.DataFrame:
    """Load recent insider trades from database."""
    engine = get_postgres_engine()
    cutoff = (datetime.now() - timedelta(days=days)).strftime('%Y-%m-%d')
    query = f"""
        SELECT filed_date, issuer_symbol, issuer_name, owner_cik, owner_name,
               transaction_date, transaction_code, transaction_shares,
               transaction_price_per_share, shares_after_transaction
        FROM filing_table
        WHERE transaction_date >= '{cutoff}'
          AND transaction_code = 'P'
          AND issuer_symbol IS NOT NULL
    """
    df = pd.read_sql(query, engine)
    engine.dispose()
    logger.info(f"Loaded {len(df)} recent buy trades (last {days} days)")
    return df


def prepare_features(trades_df: pd.DataFrame, metadata: dict):
    """
    Prepare feature matrix for new trades to match training features.
    Creates placeholder features — in production you'd compute full rolling features.
    """
    feature_cols = metadata['feature_cols']

    # Aggregate to stock level
    trades_df['transaction_shares'] = pd.to_numeric(trades_df['transaction_shares'], errors='coerce').fillna(0)
    trades_df['transaction_price_per_share'] = pd.to_numeric(trades_df['transaction_price_per_share'], errors='coerce').fillna(0)
    trades_df['total_value'] = trades_df['transaction_shares'] * trades_df['transaction_price_per_share']

    agg = trades_df.groupby('issuer_symbol').agg(
        total_buy_value=('total_value', 'sum'),
        total_buy_shares=('transaction_shares', 'sum'),
        avg_price=('transaction_price_per_share', 'mean'),
        num_unique_insiders=('owner_cik', 'nunique'),
        num_transactions=('transaction_shares', 'count'),
        issuer_name=('issuer_name', 'first'),
        latest_date=('transaction_date', 'max'),
    ).reset_index()

    agg = agg.rename(columns={'issuer_symbol': 'symbol'})

    # Build feature DataFrame matching training columns
    X = pd.DataFrame(index=agg.index)
    for col in feature_cols:
        if col in agg.columns:
            X[col] = agg[col].values
        elif col == 'sector' or col == 'industry':
            X[col] = 'Unknown'
        else:
            X[col] = 0  # Default for missing features

    # Encode categoricals
    for col in ['sector', 'industry']:
        if col in X.columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col].astype(str))

    # Fill NaN
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    X[numeric_cols] = X[numeric_cols].fillna(0)
    X = X.replace([np.inf, -np.inf], 0)

    return X, agg


def generate_signals(model, scaler, X: pd.DataFrame, agg: pd.DataFrame,
                     threshold: float = 0.6) -> pd.DataFrame:
    """Run model inference and generate trading signals."""
    X_scaled = pd.DataFrame(scaler.transform(X), columns=X.columns, index=X.index)
    probabilities = model.predict_proba(X_scaled)[:, 1]

    signals = agg[['symbol', 'issuer_name', 'total_buy_value', 'num_unique_insiders',
                    'num_transactions', 'avg_price', 'latest_date']].copy()
    signals['probability'] = probabilities
    signals['signal'] = np.where(probabilities >= threshold, 'BUY', 'HOLD')

    # Position sizing: min(10%, (P - 0.5) * weight)
    signals['position_weight'] = np.clip((probabilities - 0.5) * 2, 0, 1)
    signals['suggested_allocation'] = np.minimum(signals['position_weight'] * 0.1, 0.1)

    signals = signals.sort_values('probability', ascending=False)
    return signals


def main():
    parser = argparse.ArgumentParser(description='Generate daily insider trading signals')
    parser.add_argument('--model-dir', type=str, default=MODEL_DIR)
    parser.add_argument('--target', type=str, default='label_90d')
    parser.add_argument('--threshold', type=float, default=0.6,
                        help='Probability threshold for BUY signal')
    parser.add_argument('--days', type=int, default=7,
                        help='Look back N days for recent trades')
    parser.add_argument('--output', type=str, default=None)
    args = parser.parse_args()

    logger.info("Starting signal generation")

    # Load model
    model, scaler, metadata = load_latest_model(args.model_dir, args.target)

    # Load recent trades
    trades_df = load_recent_trades(args.days)
    if trades_df.empty:
        print("No recent buy trades found.")
        return 0

    # Prepare features and predict
    X, agg = prepare_features(trades_df, metadata)
    signals = generate_signals(model, scaler, X, agg, threshold=args.threshold)

    # Output
    buy_signals = signals[signals['signal'] == 'BUY']

    print("\n" + "=" * 70)
    print(f"INSIDER TRADING SIGNALS ({datetime.now().strftime('%Y-%m-%d')})")
    print(f"Model: {metadata.get('model_name', 'unknown')} | Target: {args.target}")
    print(f"Threshold: {args.threshold}")
    print("=" * 70)

    if len(buy_signals) > 0:
        print(f"\nBUY SIGNALS ({len(buy_signals)} stocks):\n")
        for _, row in buy_signals.iterrows():
            print(f"  {row['symbol']:<8} P={row['probability']:.3f}  "
                  f"${row['total_buy_value']:>12,.0f} insider buys  "
                  f"{row['num_unique_insiders']} insiders  "
                  f"alloc={row['suggested_allocation']*100:.1f}%")
    else:
        print("\nNo BUY signals today.")

    print(f"\nTotal stocks analyzed: {len(signals)}")
    print(f"BUY signals: {len(buy_signals)}")
    print(f"HOLD: {(signals['signal'] == 'HOLD').sum()}")

    # Save
    if args.output is None:
        os.makedirs(os.path.join(DATA_DIR, 'signals'), exist_ok=True)
        date_str = datetime.now().strftime('%Y%m%d')
        args.output = os.path.join(DATA_DIR, 'signals', f'signals_{date_str}.csv')

    signals.to_csv(args.output, index=False)
    logger.info(f"Signals saved to {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
