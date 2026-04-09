"""
Evaluate a trained model with detailed metrics and a simple backtest.

Produces:
  - Classification report, confusion matrix
  - ROC curve and precision-recall curve
  - Simple backtest: buy when P >= threshold, hold for N days
  - Trading metrics: win rate, avg return, Sharpe estimate

Usage:
    python -m models.evaluate --model data/models/xgboost_label_90d_*_model.joblib
    python -m models.evaluate --model-dir data/models/ --target label_90d
"""

import os
import sys
import glob
import json
import argparse
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_curve, auc, precision_recall_curve,
                             roc_auc_score)
from sklearn.preprocessing import LabelEncoder

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.custom_logging import get_logger

logger = get_logger("evaluate", "evaluate.log")

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
MODEL_DIR = os.path.join(DATA_DIR, 'models')
OUTPUT_DIR = os.path.join(DATA_DIR, 'evaluation')


def load_model_artifacts(model_path: str = None, model_dir: str = None, target: str = 'label_90d'):
    """Load the latest model, scaler, and metadata."""
    if model_path:
        base = model_path.replace('_model.joblib', '')
    elif model_dir:
        # Find latest model for target
        pattern = os.path.join(model_dir, f'*_{target}_*_model.joblib')
        files = sorted(glob.glob(pattern))
        if not files:
            raise FileNotFoundError(f"No models found matching {pattern}")
        model_path = files[-1]
        base = model_path.replace('_model.joblib', '')
    else:
        raise ValueError("Provide --model or --model-dir")

    model = joblib.load(model_path)
    scaler = joblib.load(f"{base}_scaler.joblib")

    meta_path = f"{base}_metadata.json"
    with open(meta_path) as f:
        metadata = json.load(f)

    logger.info(f"Loaded model: {model_path}")
    return model, scaler, metadata


def prepare_eval_data(df: pd.DataFrame, metadata: dict, target_col: str):
    """Prepare evaluation data matching the training pipeline."""
    feature_cols = metadata['feature_cols']

    # Ensure all feature columns exist
    for col in feature_cols:
        if col not in df.columns:
            df[col] = np.nan

    X = df[feature_cols].copy()
    y = df[target_col].copy()

    # Encode categoricals
    for col in ['sector', 'industry']:
        if col in X.columns:
            le = LabelEncoder()
            X[col] = X[col].fillna('Unknown')
            X[col] = le.fit_transform(X[col].astype(str))

    # Fill NaN
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    X[numeric_cols] = X[numeric_cols].fillna(X[numeric_cols].median())
    X = X.replace([np.inf, -np.inf], 0)

    return X, y


def plot_roc_curve(y_true, y_prob, output_path):
    """Plot and save ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, color='steelblue', lw=2, label=f'ROC (AUC = {roc_auc:.3f})')
    ax.plot([0, 1], [0, 1], color='gray', linestyle='--', lw=1)
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title('ROC Curve')
    ax.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    return roc_auc


def plot_precision_recall(y_true, y_prob, output_path):
    """Plot and save precision-recall curve."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, color='coral', lw=2)
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curve')
    ax.axhline(y=y_true.mean(), color='gray', linestyle='--', label=f'Baseline ({y_true.mean():.2f})')
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def plot_threshold_analysis(y_true, y_prob, stock_returns, output_path):
    """Analyze different probability thresholds for trading decisions."""
    thresholds = np.arange(0.5, 0.95, 0.05)
    results = []

    for t in thresholds:
        mask = y_prob >= t
        if mask.sum() == 0:
            continue

        n_trades = mask.sum()
        accuracy = (y_true[mask] == 1).mean()
        avg_return = stock_returns[mask].mean() if stock_returns is not None else np.nan

        results.append({
            'threshold': t,
            'n_trades': n_trades,
            'accuracy': accuracy,
            'avg_stock_return': avg_return
        })

    if not results:
        return pd.DataFrame()

    res_df = pd.DataFrame(results)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].bar(res_df['threshold'], res_df['n_trades'], width=0.04, color='steelblue', alpha=0.8)
    axes[0].set_xlabel('Probability Threshold')
    axes[0].set_ylabel('Number of Trades')
    axes[0].set_title('Trade Count by Threshold')

    axes[1].plot(res_df['threshold'], res_df['accuracy'], 'o-', color='green')
    axes[1].set_xlabel('Probability Threshold')
    axes[1].set_ylabel('Win Rate')
    axes[1].set_title('Win Rate by Threshold')
    axes[1].axhline(y=0.5, color='gray', linestyle='--')

    if 'avg_stock_return' in res_df.columns:
        axes[2].plot(res_df['threshold'], res_df['avg_stock_return'] * 100, 'o-', color='coral')
        axes[2].set_xlabel('Probability Threshold')
        axes[2].set_ylabel('Avg Stock Return (%)')
        axes[2].set_title('Avg Return by Threshold')
        axes[2].axhline(y=0, color='gray', linestyle='--')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

    return res_df


def simple_backtest(df: pd.DataFrame, y_prob: np.ndarray,
                    threshold: float = 0.7, horizon: int = 90):
    """
    Simple backtest: buy when P(outperform) >= threshold.
    Computes trading metrics using actual forward returns.
    """
    return_col = f'stock_return_{horizon}d'
    sp_col = f'sp500_return_{horizon}d'

    if return_col not in df.columns:
        logger.warning(f"No {return_col} column for backtest")
        return {}

    df = df.copy()
    df['y_prob'] = y_prob
    signals = df[df['y_prob'] >= threshold].copy()

    if len(signals) == 0:
        print(f"No trades at threshold {threshold}")
        return {}

    stock_returns = signals[return_col].dropna()
    sp_returns = signals[sp_col].dropna() if sp_col in signals.columns else pd.Series(dtype=float)
    excess_returns = stock_returns - sp_returns if not sp_returns.empty else stock_returns

    results = {
        'threshold': threshold,
        'total_trades': len(signals),
        'avg_stock_return': stock_returns.mean(),
        'median_stock_return': stock_returns.median(),
        'avg_sp500_return': sp_returns.mean() if not sp_returns.empty else np.nan,
        'avg_excess_return': excess_returns.mean(),
        'win_rate': (excess_returns > 0).mean(),
        'best_trade': stock_returns.max(),
        'worst_trade': stock_returns.min(),
        'sharpe_estimate': excess_returns.mean() / excess_returns.std() if excess_returns.std() > 0 else 0,
        'pct_positive': (stock_returns > 0).mean(),
    }

    print(f"\n{'='*60}")
    print(f"SIMPLE BACKTEST (threshold={threshold}, horizon={horizon}d)")
    print(f"{'='*60}")
    print(f"Total trades:       {results['total_trades']:,}")
    print(f"Avg stock return:   {results['avg_stock_return']*100:+.2f}%")
    print(f"Avg S&P return:     {results['avg_sp500_return']*100:+.2f}%")
    print(f"Avg excess return:  {results['avg_excess_return']*100:+.2f}%")
    print(f"Win rate (vs S&P):  {results['win_rate']*100:.1f}%")
    print(f"Sharpe estimate:    {results['sharpe_estimate']:.3f}")
    print(f"Best trade:         {results['best_trade']*100:+.2f}%")
    print(f"Worst trade:        {results['worst_trade']*100:+.2f}%")
    print(f"% positive return:  {results['pct_positive']*100:.1f}%")

    return results


def main():
    parser = argparse.ArgumentParser(description='Evaluate trained model')
    parser.add_argument('--model', type=str, default=None, help='Path to model joblib file')
    parser.add_argument('--model-dir', type=str, default=MODEL_DIR)
    parser.add_argument('--dataset', type=str,
                        default=os.path.join(DATA_DIR, 'training', 'training_dataset.parquet'))
    parser.add_argument('--target', type=str, default='label_90d')
    parser.add_argument('--threshold', type=float, default=0.7,
                        help='Probability threshold for buy signal')
    parser.add_argument('--val-year', type=int, default=None,
                        help='Specific year to evaluate on (uses latest year if not specified)')
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load model
    model, scaler, metadata = load_model_artifacts(args.model, args.model_dir, args.target)

    # Load data
    df = pd.read_parquet(args.dataset)
    df['event_date'] = pd.to_datetime(df['event_date'])

    # Use validation set (latest year or specified year)
    if args.val_year:
        eval_df = df[df['event_date'].dt.year == args.val_year]
    else:
        latest_year = df['event_date'].dt.year.max()
        eval_df = df[df['event_date'].dt.year == latest_year]

    logger.info(f"Evaluation set: {len(eval_df):,} rows")

    if len(eval_df) == 0:
        logger.error("No data for evaluation")
        return 1

    # Prepare and predict
    X, y = prepare_eval_data(eval_df, metadata, args.target)
    X_scaled = pd.DataFrame(scaler.transform(X), columns=X.columns, index=X.index)

    y_pred = model.predict(X_scaled)
    y_prob = model.predict_proba(X_scaled)[:, 1]

    # ─── Classification report ───────────────────────────────────────────
    print("\n" + "=" * 60)
    print("CLASSIFICATION REPORT")
    print("=" * 60)
    print(classification_report(y, y_pred, target_names=['Underperform', 'Outperform']))

    print("Confusion Matrix:")
    cm = confusion_matrix(y, y_pred)
    print(cm)

    # ─── Plots ───────────────────────────────────────────────────────────
    roc_auc = plot_roc_curve(y, y_prob, os.path.join(OUTPUT_DIR, 'roc_curve.png'))
    plot_precision_recall(y, y_prob, os.path.join(OUTPUT_DIR, 'precision_recall.png'))

    # Stock returns for backtest
    return_col = f'stock_return_{args.target.split("_")[1]}'
    stock_returns = eval_df[return_col] if return_col in eval_df.columns else None

    threshold_df = plot_threshold_analysis(y, y_prob, stock_returns,
                                           os.path.join(OUTPUT_DIR, 'threshold_analysis.png'))
    if not threshold_df.empty:
        print("\nThreshold Analysis:")
        print(threshold_df.to_string(index=False))

    # ─── Backtest ────────────────────────────────────────────────────────
    horizon = int(args.target.split('_')[1].replace('d', ''))
    backtest_results = simple_backtest(eval_df, y_prob, threshold=args.threshold, horizon=horizon)

    # Save results
    results = {
        'roc_auc': roc_auc,
        'backtest': backtest_results,
    }
    with open(os.path.join(OUTPUT_DIR, 'evaluation_results.json'), 'w') as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nEvaluation artifacts saved to {OUTPUT_DIR}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
