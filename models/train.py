"""
Train binary classifiers to predict stock outperformance vs S&P 500.

Models:
  - Logistic Regression (baseline)
  - Random Forest
  - XGBoost

Training strategy:
  - Walk-forward cross-validation (no data leakage)
  - Handles class imbalance
  - Saves best model + metrics

Usage:
    python -m models.train
    python -m models.train --dataset data/training/training_dataset.parquet --target label_90d
    python -m models.train --model xgboost --target label_60d
"""

import os
import sys
import argparse
import json
import joblib
import pandas as pd
import numpy as np
from datetime import datetime

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, classification_report,
                             confusion_matrix)
from xgboost import XGBClassifier

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.custom_logging import get_logger

logger = get_logger("train", "train.log")

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data')
MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'models')


# ─── Feature / ID column classification ──────────────────────────────────────

ID_COLS = ['symbol', 'event_date', 'issuer_name', 'owner_cik', 'owner_name']
LABEL_PREFIXES = ('label_', 'stock_return_', 'sp500_return_')
CATEGORICAL_COLS = ['sector', 'industry']


def get_feature_columns(df: pd.DataFrame, target_col: str) -> list:
    """Return list of columns to use as features (exclude IDs, labels, target)."""
    exclude = set(ID_COLS + [target_col])
    exclude.update(c for c in df.columns if any(c.startswith(p) for p in LABEL_PREFIXES))
    features = [c for c in df.columns if c not in exclude]
    return features


# ─── Data preparation ────────────────────────────────────────────────────────

def prepare_data(df: pd.DataFrame, target_col: str):
    """
    Prepare features and target:
    - Encode categoricals
    - Fill NaN with median (for tree models) or 0
    - Return X, y, feature_names
    """
    feature_cols = get_feature_columns(df, target_col)

    X = df[feature_cols].copy()
    y = df[target_col].copy()

    # Encode categorical columns
    label_encoders = {}
    for col in CATEGORICAL_COLS:
        if col in X.columns:
            le = LabelEncoder()
            X[col] = X[col].fillna('Unknown')
            X[col] = le.fit_transform(X[col].astype(str))
            label_encoders[col] = le

    # Fill numeric NaN with column median
    numeric_cols = X.select_dtypes(include=[np.number]).columns
    X[numeric_cols] = X[numeric_cols].fillna(X[numeric_cols].median())

    # Replace any remaining inf
    X = X.replace([np.inf, -np.inf], 0)

    return X, y, feature_cols, label_encoders


# ─── Walk-forward cross-validation ──────────────────────────────────────────

def walk_forward_split(df: pd.DataFrame, min_train_years: int = 3, val_years: int = 1):
    """
    Generate walk-forward train/val splits.
    E.g., train on 2011-2019, validate on 2020; train on 2011-2020, validate on 2021; etc.
    """
    df = df.copy()
    df['year'] = df['event_date'].dt.year
    years = sorted(df['year'].unique())

    splits = []
    for i in range(min_train_years, len(years)):
        train_years = years[:i]
        val_year = years[i]

        train_idx = df[df['year'].isin(train_years)].index
        val_idx = df[df['year'] == val_year].index

        if len(train_idx) >= 100 and len(val_idx) >= 20:
            splits.append((train_idx, val_idx, train_years, val_year))

    return splits


# ─── Model factories ────────────────────────────────────────────────────────

def get_model(model_name: str, random_state: int = 42):
    """Return an untrained model instance."""
    if model_name == 'logistic':
        return LogisticRegression(
            max_iter=1000,
            class_weight='balanced',
            random_state=random_state,
            C=1.0
        )
    elif model_name == 'random_forest':
        return RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=20,
            class_weight='balanced',
            random_state=random_state,
            n_jobs=-1
        )
    elif model_name == 'xgboost':
        return XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            min_child_weight=10,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            eval_metric='logloss',
            use_label_encoder=False
        )
    else:
        raise ValueError(f"Unknown model: {model_name}")


# ─── Training loop ──────────────────────────────────────────────────────────

def train_and_evaluate(df: pd.DataFrame, model_name: str, target_col: str):
    """
    Train with walk-forward CV and report metrics for each fold + aggregate.
    """
    X, y, feature_cols, label_encoders = prepare_data(df, target_col)
    splits = walk_forward_split(df)

    if not splits:
        logger.error("Not enough data for walk-forward splits")
        return None

    logger.info(f"Walk-forward CV: {len(splits)} folds")

    all_metrics = []
    best_auc = 0
    best_model = None
    best_scaler = None

    for fold_idx, (train_idx, val_idx, train_years, val_year) in enumerate(splits):
        X_train, X_val = X.loc[train_idx], X.loc[val_idx]
        y_train, y_val = y.loc[train_idx], y.loc[val_idx]

        # Scale features (important for logistic regression)
        scaler = StandardScaler()
        X_train_scaled = pd.DataFrame(scaler.fit_transform(X_train),
                                      columns=X_train.columns, index=X_train.index)
        X_val_scaled = pd.DataFrame(scaler.transform(X_val),
                                    columns=X_val.columns, index=X_val.index)

        model = get_model(model_name)

        # For XGBoost, handle class imbalance via scale_pos_weight
        if model_name == 'xgboost':
            neg_count = (y_train == 0).sum()
            pos_count = (y_train == 1).sum()
            if pos_count > 0:
                model.set_params(scale_pos_weight=neg_count / pos_count)

        model.fit(X_train_scaled, y_train)

        # Predictions
        y_pred = model.predict(X_val_scaled)
        y_prob = model.predict_proba(X_val_scaled)[:, 1]

        # Metrics
        metrics = {
            'fold': fold_idx + 1,
            'val_year': val_year,
            'train_years': f"{min(train_years)}-{max(train_years)}",
            'train_size': len(y_train),
            'val_size': len(y_val),
            'accuracy': accuracy_score(y_val, y_pred),
            'precision': precision_score(y_val, y_pred, zero_division=0),
            'recall': recall_score(y_val, y_pred, zero_division=0),
            'f1': f1_score(y_val, y_pred, zero_division=0),
            'auc_roc': roc_auc_score(y_val, y_prob) if len(y_val.unique()) > 1 else 0,
            'pct_predicted_positive': (y_pred == 1).mean(),
        }
        all_metrics.append(metrics)

        logger.info(f"Fold {fold_idx+1} (val={val_year}): "
                     f"AUC={metrics['auc_roc']:.3f}, "
                     f"Acc={metrics['accuracy']:.3f}, "
                     f"Prec={metrics['precision']:.3f}, "
                     f"Recall={metrics['recall']:.3f}")

        if metrics['auc_roc'] > best_auc:
            best_auc = metrics['auc_roc']
            best_model = model
            best_scaler = scaler

    # ─── Aggregate metrics ───────────────────────────────────────────────
    metrics_df = pd.DataFrame(all_metrics)
    print("\n" + "=" * 70)
    print(f"WALK-FORWARD CV RESULTS: {model_name.upper()}")
    print(f"Target: {target_col}")
    print("=" * 70)
    print(metrics_df.to_string(index=False))
    print("\nAVERAGE METRICS:")
    for col in ['accuracy', 'precision', 'recall', 'f1', 'auc_roc']:
        print(f"  {col:<12}: {metrics_df[col].mean():.4f} (+/- {metrics_df[col].std():.4f})")

    # ─── Feature importance ──────────────────────────────────────────────
    if hasattr(best_model, 'feature_importances_'):
        fi = pd.DataFrame({
            'feature': feature_cols,
            'importance': best_model.feature_importances_
        }).sort_values('importance', ascending=False)
        print("\nTop 15 Features:")
        for _, row in fi.head(15).iterrows():
            print(f"  {row['feature']:<35} {row['importance']:.4f}")
    elif hasattr(best_model, 'coef_'):
        fi = pd.DataFrame({
            'feature': feature_cols,
            'coefficient': best_model.coef_[0]
        }).sort_values('coefficient', ascending=False, key=abs)
        print("\nTop 15 Feature Coefficients:")
        for _, row in fi.head(15).iterrows():
            print(f"  {row['feature']:<35} {row['coefficient']:+.4f}")

    return {
        'model': best_model,
        'scaler': best_scaler,
        'label_encoders': label_encoders,
        'feature_cols': feature_cols,
        'metrics': metrics_df,
        'best_auc': best_auc
    }


def save_model(result: dict, model_name: str, target_col: str):
    """Save model, scaler, metadata to disk."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    prefix = f"{model_name}_{target_col}_{timestamp}"

    # Save model
    model_path = os.path.join(MODEL_DIR, f"{prefix}_model.joblib")
    joblib.dump(result['model'], model_path)

    # Save scaler
    scaler_path = os.path.join(MODEL_DIR, f"{prefix}_scaler.joblib")
    joblib.dump(result['scaler'], scaler_path)

    # Save metadata
    metadata = {
        'model_name': model_name,
        'target_col': target_col,
        'feature_cols': result['feature_cols'],
        'best_auc': result['best_auc'],
        'timestamp': timestamp,
        'model_path': model_path,
        'scaler_path': scaler_path,
    }
    meta_path = os.path.join(MODEL_DIR, f"{prefix}_metadata.json")
    with open(meta_path, 'w') as f:
        json.dump(metadata, f, indent=2, default=str)

    # Save metrics
    metrics_path = os.path.join(MODEL_DIR, f"{prefix}_cv_metrics.csv")
    result['metrics'].to_csv(metrics_path, index=False)

    logger.info(f"Model saved to {model_path}")
    logger.info(f"Metadata saved to {meta_path}")
    print(f"\nModel artifacts saved to {MODEL_DIR}/")

    return model_path


def main():
    parser = argparse.ArgumentParser(description='Train insider trading ML models')
    parser.add_argument('--dataset', type=str,
                        default=os.path.join(DATA_DIR, 'training', 'training_dataset.parquet'))
    parser.add_argument('--target', type=str, default='label_90d',
                        help='Target column (label_30d, label_60d, label_90d)')
    parser.add_argument('--model', type=str, default='all',
                        choices=['logistic', 'random_forest', 'xgboost', 'all'],
                        help='Model to train')
    args = parser.parse_args()

    logger.info(f"Loading dataset from {args.dataset}")
    df = pd.read_parquet(args.dataset)
    df['event_date'] = pd.to_datetime(df['event_date'])
    logger.info(f"Dataset: {df.shape[0]:,} rows x {df.shape[1]} columns")

    models_to_train = ['logistic', 'random_forest', 'xgboost'] if args.model == 'all' else [args.model]
    best_overall = None
    best_overall_auc = 0

    for model_name in models_to_train:
        print(f"\n{'='*70}")
        print(f"TRAINING: {model_name.upper()}")
        print(f"{'='*70}")

        result = train_and_evaluate(df, model_name, args.target)
        if result is None:
            continue

        save_model(result, model_name, args.target)

        if result['best_auc'] > best_overall_auc:
            best_overall_auc = result['best_auc']
            best_overall = model_name

    if best_overall:
        print(f"\n{'='*70}")
        print(f"BEST MODEL: {best_overall.upper()} (AUC = {best_overall_auc:.4f})")
        print(f"{'='*70}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
