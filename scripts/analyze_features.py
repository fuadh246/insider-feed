"""
Analyze the training dataset to find insights before model training.

Generates a report with:
  1. Dataset overview and class balance
  2. Feature distributions and correlations
  3. Feature importance (univariate) for predicting outperformance
  4. Insider activity patterns that correlate with outperformance
  5. Temporal patterns (seasonality, market regime effects)
  6. Saves charts to data/analysis/

Usage:
    python -m scripts.analyze_features
    python -m scripts.analyze_features --dataset data/training/training_dataset.parquet
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.custom_logging import get_logger

logger = get_logger("analyze_features", "analyze_features.log")

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
OUTPUT_DIR = os.path.join(DATA_DIR, 'analysis')


def setup_output_dir():
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def dataset_overview(df: pd.DataFrame, target_col: str = 'label_90d'):
    """Print and log dataset overview statistics."""
    print("\n" + "=" * 70)
    print("DATASET OVERVIEW")
    print("=" * 70)
    print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    print(f"Symbols: {df['symbol'].nunique():,}")
    print(f"Date range: {df['event_date'].min().date()} to {df['event_date'].max().date()}")

    print(f"\nTarget: {target_col}")
    dist = df[target_col].value_counts()
    print(f"  Outperform (1): {dist.get(1, 0):,} ({dist.get(1, 0)/len(df)*100:.1f}%)")
    print(f"  Underperform (0): {dist.get(0, 0):,} ({dist.get(0, 0)/len(df)*100:.1f}%)")

    print(f"\nMissing values:")
    missing = df.isnull().sum()
    cols_with_missing = missing[missing > 0].sort_values(ascending=False)
    for col, count in cols_with_missing.head(15).items():
        print(f"  {col}: {count:,} ({count/len(df)*100:.1f}%)")

    print(f"\nNumeric features: {len(df.select_dtypes(include=[np.number]).columns)}")
    print(f"Categorical features: {len(df.select_dtypes(include=['object']).columns)}")


def analyze_feature_importance(df: pd.DataFrame, target_col: str = 'label_90d'):
    """
    Compute univariate feature importance using:
    - Point-biserial correlation for numeric features
    - AUC-like ranking via rank-biserial correlation
    """
    print("\n" + "=" * 70)
    print("UNIVARIATE FEATURE IMPORTANCE")
    print("=" * 70)

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    feature_cols = [c for c in numeric_cols
                    if not c.startswith('label_')
                    and not c.startswith('stock_return_')
                    and not c.startswith('sp500_return_')
                    and c != target_col]

    importance = []
    for col in feature_cols:
        valid = df[[col, target_col]].dropna()
        if len(valid) < 50:
            continue
        try:
            corr, pval = stats.pointbiserialr(valid[target_col], valid[col])
            # Mean difference between classes
            mean_1 = valid[valid[target_col] == 1][col].mean()
            mean_0 = valid[valid[target_col] == 0][col].mean()
            importance.append({
                'feature': col,
                'correlation': corr,
                'p_value': pval,
                'mean_outperform': mean_1,
                'mean_underperform': mean_0,
                'mean_diff_pct': ((mean_1 - mean_0) / abs(mean_0) * 100) if mean_0 != 0 else np.nan,
                'n_valid': len(valid)
            })
        except Exception:
            continue

    if not importance:
        print("No features with enough data to analyze")
        return pd.DataFrame()

    imp_df = pd.DataFrame(importance).sort_values('correlation', ascending=False, key=abs)

    print("\nTop 15 features by absolute correlation with outperformance:")
    print("-" * 70)
    for _, row in imp_df.head(15).iterrows():
        sig = "***" if row['p_value'] < 0.001 else "**" if row['p_value'] < 0.01 else "*" if row['p_value'] < 0.05 else ""
        print(f"  {row['feature']:<35} r={row['correlation']:+.4f}  p={row['p_value']:.4f} {sig}")

    # Save plot
    fig, ax = plt.subplots(figsize=(12, 8))
    top = imp_df.head(20)
    colors = ['green' if c > 0 else 'red' for c in top['correlation']]
    ax.barh(range(len(top)), top['correlation'], color=colors, alpha=0.7)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels(top['feature'], fontsize=9)
    ax.set_xlabel('Correlation with Outperformance')
    ax.set_title('Top 20 Features by Correlation with S&P 500 Outperformance')
    ax.axvline(x=0, color='black', linewidth=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'feature_importance.png'), dpi=150)
    plt.close()

    imp_df.to_csv(os.path.join(OUTPUT_DIR, 'feature_importance.csv'), index=False)
    return imp_df


def analyze_insider_patterns(df: pd.DataFrame, target_col: str = 'label_90d'):
    """Analyze which insider activity patterns predict outperformance."""
    print("\n" + "=" * 70)
    print("INSIDER ACTIVITY PATTERNS")
    print("=" * 70)

    # Cluster activity vs outperformance
    for window in [30, 60, 90]:
        cluster_col = f'cluster_indicator_{window}d'
        if cluster_col in df.columns:
            valid = df[[cluster_col, target_col]].dropna()
            if len(valid) > 0:
                cluster_rate = valid.groupby(cluster_col)[target_col].mean()
                print(f"\n  Cluster activity ({window}d):")
                for val, rate in cluster_rate.items():
                    label = "Cluster" if val == 1 else "No cluster"
                    n = (valid[cluster_col] == val).sum()
                    print(f"    {label}: {rate*100:.1f}% outperform (n={n:,})")

    # Number of unique insiders vs outperformance
    for window in [30, 90]:
        col = f'distinct_insiders_{window}d'
        if col in df.columns:
            valid = df[[col, target_col]].dropna()
            if len(valid) > 0:
                valid['insider_bucket'] = pd.cut(valid[col], bins=[0, 1, 2, 3, 5, 100],
                                                 labels=['1', '2', '3', '4-5', '6+'])
                bucket_rates = valid.groupby('insider_bucket', observed=True)[target_col].agg(['mean', 'count'])
                print(f"\n  Unique insiders ({window}d) vs outperformance:")
                for bucket, row in bucket_rates.iterrows():
                    print(f"    {bucket} insiders: {row['mean']*100:.1f}% outperform (n={int(row['count']):,})")

    # Buy-to-sell ratio buckets
    for window in [30, 90]:
        col = f'buy_sell_ratio_{window}d'
        if col in df.columns:
            valid = df[[col, target_col]].dropna()
            valid = valid[valid[col] < np.inf]  # exclude inf
            if len(valid) > 0:
                valid['ratio_bucket'] = pd.cut(valid[col], bins=[-np.inf, 0.5, 1, 2, 5, np.inf],
                                               labels=['<0.5', '0.5-1', '1-2', '2-5', '>5'])
                bucket_rates = valid.groupby('ratio_bucket', observed=True)[target_col].agg(['mean', 'count'])
                print(f"\n  Buy-to-sell ratio ({window}d) vs outperformance:")
                for bucket, row in bucket_rates.iterrows():
                    print(f"    ratio {bucket}: {row['mean']*100:.1f}% outperform (n={int(row['count']):,})")


def analyze_temporal_patterns(df: pd.DataFrame, target_col: str = 'label_90d'):
    """Analyze time-based patterns in outperformance."""
    print("\n" + "=" * 70)
    print("TEMPORAL PATTERNS")
    print("=" * 70)

    df = df.copy()
    df['year'] = df['event_date'].dt.year
    df['month'] = df['event_date'].dt.month
    df['quarter'] = df['event_date'].dt.quarter
    df['day_of_week'] = df['event_date'].dt.dayofweek

    # Yearly outperformance rate
    yearly = df.groupby('year')[target_col].agg(['mean', 'count'])
    print("\nOutperformance rate by year:")
    for year, row in yearly.iterrows():
        print(f"  {year}: {row['mean']*100:.1f}% (n={int(row['count']):,})")

    # Monthly patterns
    monthly = df.groupby('month')[target_col].agg(['mean', 'count'])
    print("\nOutperformance rate by month:")
    month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun',
                   'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    for month, row in monthly.iterrows():
        print(f"  {month_names[int(month)-1]}: {row['mean']*100:.1f}% (n={int(row['count']):,})")

    # Market regime: outperformance during bull vs bear
    if 'sp500_above_200dma' in df.columns:
        regime = df.groupby('sp500_above_200dma')[target_col].agg(['mean', 'count'])
        print("\nOutperformance by market regime (S&P vs 200DMA):")
        for val, row in regime.iterrows():
            label = "Bull (above 200DMA)" if val == 1 else "Bear (below 200DMA)"
            print(f"  {label}: {row['mean']*100:.1f}% (n={int(row['count']):,})")

    # Save yearly chart
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    yearly['mean'].plot(kind='bar', ax=axes[0], color='steelblue', alpha=0.8)
    axes[0].set_title('Outperformance Rate by Year')
    axes[0].set_ylabel('% Outperforming S&P 500')
    axes[0].axhline(y=0.5, color='red', linestyle='--', alpha=0.5, label='50%')
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=45)

    monthly['mean'].plot(kind='bar', ax=axes[1], color='coral', alpha=0.8)
    axes[1].set_title('Outperformance Rate by Month')
    axes[1].set_ylabel('% Outperforming S&P 500')
    axes[1].axhline(y=0.5, color='red', linestyle='--', alpha=0.5)
    axes[1].set_xticklabels(month_names, rotation=45)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'temporal_patterns.png'), dpi=150)
    plt.close()


def analyze_sector_patterns(df: pd.DataFrame, target_col: str = 'label_90d'):
    """Analyze outperformance by sector."""
    if 'sector' not in df.columns:
        print("\nNo sector data available (run with --skip-sectors=False)")
        return

    print("\n" + "=" * 70)
    print("SECTOR PATTERNS")
    print("=" * 70)

    valid = df[df['sector'] != 'Unknown']
    if len(valid) == 0:
        print("No sector data available")
        return

    sector_stats = valid.groupby('sector')[target_col].agg(['mean', 'count']).sort_values('mean', ascending=False)
    print("\nOutperformance rate by sector:")
    for sector, row in sector_stats.iterrows():
        if row['count'] >= 10:
            print(f"  {sector:<30} {row['mean']*100:.1f}% (n={int(row['count']):,})")

    # Save chart
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_data = sector_stats[sector_stats['count'] >= 10].sort_values('mean')
    colors = ['green' if m > 0.5 else 'red' for m in plot_data['mean']]
    ax.barh(range(len(plot_data)), plot_data['mean'], color=colors, alpha=0.7)
    ax.set_yticks(range(len(plot_data)))
    ax.set_yticklabels(plot_data.index, fontsize=9)
    ax.set_xlabel('Outperformance Rate')
    ax.set_title('Insider Buy Outperformance Rate by Sector')
    ax.axvline(x=0.5, color='black', linestyle='--', alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'sector_patterns.png'), dpi=150)
    plt.close()


def generate_correlation_matrix(df: pd.DataFrame, target_col: str = 'label_90d'):
    """Generate and save feature correlation heatmap."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    feature_cols = [c for c in numeric_cols
                    if not c.startswith('label_')
                    and not c.startswith('stock_return_')
                    and not c.startswith('sp500_return_')
                    and c != target_col]

    # Pick top features by variance (max 25 for readability)
    top_features = df[feature_cols].var().nlargest(25).index.tolist()
    top_features.append(target_col)

    corr = df[top_features].corr()

    fig, ax = plt.subplots(figsize=(16, 14))
    sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', center=0,
                square=True, ax=ax, annot_kws={'size': 7})
    ax.set_title('Feature Correlation Matrix (Top 25 by Variance + Target)')
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, 'correlation_matrix.png'), dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Analyze training dataset for insights')
    parser.add_argument('--dataset', type=str,
                        default=os.path.join(DATA_DIR, 'training', 'training_dataset.parquet'))
    parser.add_argument('--target', type=str, default='label_90d',
                        help='Target column name')
    args = parser.parse_args()

    logger.info("Starting feature analysis")
    setup_output_dir()

    df = pd.read_parquet(args.dataset)
    df['event_date'] = pd.to_datetime(df['event_date'])

    dataset_overview(df, args.target)
    imp_df = analyze_feature_importance(df, args.target)
    analyze_insider_patterns(df, args.target)
    analyze_temporal_patterns(df, args.target)
    analyze_sector_patterns(df, args.target)
    generate_correlation_matrix(df, args.target)

    print("\n" + "=" * 70)
    print(f"Analysis complete. Charts saved to {OUTPUT_DIR}/")
    print("  - feature_importance.png / .csv")
    print("  - temporal_patterns.png")
    print("  - sector_patterns.png")
    print("  - correlation_matrix.png")
    print("=" * 70)

    return 0


if __name__ == "__main__":
    sys.exit(main())
