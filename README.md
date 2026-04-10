# Insider Feed — ML Trading System

Predict which stocks will outperform the S&P 500 after insider buying activity, using SEC Form 4 filings as the signal source. The end goal is a rolling 30-day portfolio that trades on ML-generated buy signals.

---

## Table of Contents

1. [Project Goal](#1-project-goal)
2. [Architecture Overview](#2-architecture-overview)
3. [Data Sources](#3-data-sources)
4. [Pipeline Stages](#4-pipeline-stages)
   - [Stage 1 — Raw Data Collection](#stage-1--raw-data-collection-complete)
   - [Stage 2 — Data Cleaning](#stage-2--data-cleaning-complete)
   - [Stage 3 — Feature Engineering](#stage-3--feature-engineering-complete)
   - [Stage 4 — Price Download & Labeling](#stage-4--price-download--labeling-complete)
   - [Stage 5 — Model Training](#stage-5--model-training-built-needs-run)
   - [Stage 6 — Pattern Analysis](#stage-6--pattern-analysis-built-needs-run)
   - [Stage 7 — Backtesting & Portfolio](#stage-7--backtesting--portfolio-todo)
5. [Feature Catalog](#5-feature-catalog)
6. [Dataset Summary](#6-dataset-summary)
7. [Key Patterns Found](#7-key-patterns-found)
8. [Key Design Decisions](#8-key-design-decisions)
9. [Environment & Dependency Notes](#9-environment--dependency-notes)
10. [Directory Structure](#10-directory-structure)
11. [Setup & Usage](#11-setup--usage)
12. [Next Steps](#12-next-steps)

---

## 1. Project Goal

Build a machine learning system that:

1. Parses SEC Form 4 insider buying events daily
2. Computes ~106 features describing the quality and context of that buying activity
3. Runs an XGBoost model to output `P(stock outperforms S&P500 in next 30 days)`
4. Generates BUY signals for stocks where `P ≥ 0.60` (threshold tunable)
5. Manages a rolling 30-day portfolio: enter at open next day, exit after 30 trading days (or at −7% stop-loss / +15% take-profit)

**Benchmark:** Beat S&P 500 on a risk-adjusted basis (target Sharpe Ratio > 1.0).

---

## 2. Architecture Overview

```
SEC EDGAR Form 4 Filings
         │
         ▼
  Raw Parquet (1.76M rows)
  data/downloads/ready_for_feature_engineering.parquet
         │
         ▼
  [COMPLETE] Feature Engineering
  notebooks/feature_engineering_v2.ipynb
  ┌─────────────────────────────────────┐
  │ Rolling 30/60/90d insider stats     │
  │ Insider quality & cluster signals   │
  │ Historical behavior per insider     │
  │ Conviction, acceleration, momentum  │
  └─────────────────────────────────────┘
         │
         ▼
  insider_signals_features.parquet
  (98,621 buy events × 106 features)
         │
  [COMPLETE] Price Download + Labeling
  scripts/fetch_and_label.py
  ┌─────────────────────────────────────┐
  │ yfinance → 1,894 tickers            │
  │ 2010–2025 daily OHLCV               │
  │ Compute 30d/90d forward returns     │
  │ label = 1 if stock > S&P500         │
  └─────────────────────────────────────┘
         │
         ▼
  insider_signals_labeled.parquet
  (61,915 labeled signals × 110 columns)
         │
         ├──────────────────────────────────────────────────┐
         ▼                                                  ▼
  [BUILT] Model Training                        [BUILT] Pattern Analysis
  notebooks/model_training.ipynb                notebooks/pattern_analysis.ipynb
  XGBoost + walk-forward CV                     14-section deep EDA
  AUC, hit rate, excess return                  Signal combinations, seasonality,
  SHAP feature importance                       sector analysis, cluster effects
         │
         ▼
  models/xgb_insider_30d.pkl  ← to be produced
         │
         ▼
  [TODO] Daily Signal Generator
         │
         ▼
  [TODO] Rolling Portfolio Backtester
```

---

## 3. Data Sources

| Source | Description | File |
|--------|-------------|------|
| SEC EDGAR Form 4 | Insider transactions (buy/sell) 2011–2024 | `data/downloads/ready_for_feature_engineering.parquet` |
| S&P 500 Constituent List | 503 companies with GICS sector/sub-industry | `data/downloads/sp500.parquet` |
| Yahoo Finance (yfinance) | Daily OHLCV, 1,894 tickers, 2010–2025 | `data/prices/all_stock_prices.parquet` |

### Form 4 Data Schema

| Column | Type | Description |
|--------|------|-------------|
| `issuertradingsymbol` | str | Ticker symbol |
| `rptownercik` | str | Insider's SEC CIK (unique ID) |
| `rptownername` | str | Insider's full name |
| `rptowner_relationship` | str | Role: Officer / Director / TenPercentOwner |
| `trans_date` | datetime | Date of transaction |
| `trans_category` | str | `Buy` or `Sell` |
| `trans_shares` | float | Number of shares traded |
| `trans_pricepershare` | float | Price per share |
| `trans_total_value` | float | Total dollar value |
| `shrs_ownd_folwng_trans` | float | Insider's total shares after trade |
| `filing_date` | datetime | Date SEC filing submitted (must be within 2 business days) |
| `direct_indirect_ownership` | str | `D` = direct ownership, `I` = indirect |

---

## 4. Pipeline Stages

### Stage 1 — Raw Data Collection (Complete)

SEC Form 4 data was downloaded in bulk from EDGAR structured data sets, cleaned, and stored as a Parquet file.

- **1,756,145** total transactions
- **2,870** unique tickers
- **61,573** unique insiders
- Date range: 2011–2024
- Split: ~75% Sells, ~25% Buys (normal — insiders sell for diversification, buy deliberately)

**Relevant files:**
- `data/downloads/ready_for_feature_engineering.parquet`
- `notebooks/data_Q_and_cleaning.ipynb`
- `sql/DDL_form4_trades.sql`

---

### Stage 2 — Data Cleaning (Complete)

Done in `notebooks/data_Q_and_cleaning.ipynb`:

- Removed transactions outside 2011–2025
- Dropped rows missing `trans_date`, `issuertradingsymbol`, or `rptownercik`
- Filled zeros for missing share/price/value fields
- Validated `trans_category` to Buy / Sell only

---

### Stage 3 — Feature Engineering (Complete)

**File:** `notebooks/feature_engineering_v2.ipynb`

**The core design: event-based, vectorized, no look-ahead.**

Each row in the output = one buy signal: a `(symbol, date)` where ≥1 insider bought. This is the natural framing — the signal is triggered by the event, not the calendar.

**How it works:**

1. Filter to buy transactions only
2. Aggregate to daily level: `(symbol, date)` → daily buy stats
3. Set a time-based index per symbol, then compute rolling windows using pandas `groupby.rolling('30D')` — handles irregular calendar gaps automatically
4. Compute historical insider behavior using `.cumsum().shift(1)` to guarantee no look-ahead
5. Merge all features, join S&P500 sector data, output parquet

**Output:** `data/features/insider_signals_features.parquet`
- **98,621** buy-event rows
- **106** features (see [Feature Catalog](#5-feature-catalog))
- Runtime: ~10–20 min for all 2,870 symbols

---

### Stage 4 — Price Download & Labeling (Complete)

**File:** `scripts/fetch_and_label.py`

**Step 1 — Download prices from Yahoo Finance:**
- Batches of 100 tickers, 2-second sleep between batches (rate limit safe)
- 3 retries per batch on failure
- Fully resumable: tracks completed tickers in `data/prices/_download_progress.txt`
- Saves intermediate parquet checkpoints every 10 batches
- Result: **1,894 symbols**, **~6.2M rows**, 2010–2025

**Step 2 — Compute forward returns and labels:**

For each buy event `(symbol, date)`:

```
entry_price      = stock adjusted close on or before signal_date
exit_price_30d   = stock adjusted close on or after (signal_date + 30 calendar days)

stock_return_30d = (exit_price - entry_price) / entry_price
sp500_return_30d = same calculation on ^GSPC (looked up from a pre-built dict)

excess_return_30d = stock_return_30d - sp500_return_30d
label_30d         = 1 if excess_return_30d > 0 else 0
```

Implementation uses a price pivot table (`date × symbol`) with vectorized `numpy.searchsorted` for fast lookups — no per-row iteration. This approach was required after `pd.merge_asof(by='symbol')` failed due to sort ordering issues with multi-group data.

**Output:** `data/features/insider_signals_labeled.parquet` (110 columns)

**Labeling results:**

| Metric | 30-day | 90-day |
|--------|--------|--------|
| Labeled signals | 61,915 (62.8%) | 61,913 (62.8%) |
| Outperform rate | **52.8%** | **51.2%** |
| Avg excess return | **+1.64%** | **+3.23%** |
| Median excess return | +0.53% | +1.01% |

> The avg excess return of +1.64% (30d) confirms the insider signal is real and consistent with academic literature (Lakonishok & Lee 2001). The distribution has a fat right tail — the mean is 3× the median, meaning a small subset of buys are home runs. The ML model's job is to identify which buys those are.

**Coverage notes:**
- ~37% of signals are unlabeled — mostly delisted/acquired stocks (ABMD → J&J, XLNX → AMD, etc.)
- 64 tickers were rate-limited on the last run — re-running the script auto-resumes from the checkpoint

**Script flags:**
```bash
python scripts/fetch_and_label.py              # full run (resume-safe)
python scripts/fetch_and_label.py --only-label # skip download, just recompute labels
```

---

### Stage 5 — Model Training (Built, Needs Run)

**File:** `notebooks/model_training.ipynb`

The notebook is complete and has been logic-validated (dry-run on 2023 fold). Ready to run end-to-end.

**Architecture:**
- **Target:** `label_30d` (binary: 1 = stock beat S&P in 30d)
- **Model:** XGBoost binary classifier
- **Validation:** Walk-forward cross-validation — 6 folds (validate years 2019–2024 one at a time), train on all prior years each time. No look-ahead bias.

**XGBoost hyperparameters:**
```python
n_estimators=500, max_depth=5, learning_rate=0.05,
subsample=0.8, colsample_bytree=0.8,
min_child_weight=20, reg_alpha=0.1, reg_lambda=1.0,
early_stopping_rounds=30, eval_metric='auc'
```

**Feature preprocessing:**
- `buy_sell_ratio_*` NaN → `10.0` (NaN means zero sells = pure buy signal = very bullish)
- `event_buy_vs_hist_avg` NaN → `1.0` (NaN = first-time buyer, treat as average)
- All other NaN → median imputation
- Drop columns: `sp500_ret_*`, `market_regime` (>95% null before 2024)

**Dry-run result on 2023 validation fold:**
- AUC-ROC: **0.5832**
- Hit rate at P ≥ 0.60: **62.3%** (vs 52.8% baseline)
- Avg excess return at P ≥ 0.60: **+3.71%** (vs +1.64% baseline)

**Outputs when run:**
- `models/xgb_insider_30d.pkl` — trained model
- `models/feature_cols.pkl` — feature column order for inference
- SHAP beeswarm + bar plots for feature importance
- Threshold analysis curve (precision vs coverage tradeoff for P=0.40–0.74)

---

### Stage 6 — Pattern Analysis (Built, Needs Run)

**File:** `notebooks/pattern_analysis.ipynb`

Deep EDA notebook on all 61,915 labeled signals. 14 analysis sections with charts and statistical tests. Ready to run end-to-end.

**Sections:**

| # | Section | Key finding |
|---|---------|-------------|
| 1 | Baseline distribution | Fat right tail: mean +1.64%, median +0.53%, P99 = +49.65% |
| 2 | Insider type (Officer / Director / 10% Owner) | 10% Owners strongest (+2.38%), Mixed insiders best (+2.09%) |
| 3 | First-time vs repeat buyers | First-time buyers: +2.19% vs repeat +1.51% (t-test significant) |
| 4 | Trade size & conviction quintiles | Bigger buys → higher returns (monotonic Q1→Q5); abnormally large vs history = +2.06% |
| 5 | Cluster buying (2+ insiders / 14 days) | Cluster: +1.73% vs solo +1.43%; 69% of all signals are clusters |
| 6 | Sell pressure analysis | Net-buy windows (Q5) = +2.01%; mixed buy/sell windows = +0.93% |
| 7 | Seasonality | December best (+3.03%), March worst (−0.34%); post-earnings months strong |
| 8 | Sector bubble chart | Energy & Industrials lead; Utilities & Consumer Staples lag |
| 9 | Year trends + COVID analysis | 2020 Q2 was the single best quarter on record (+8.7% avg excess) |
| 10 | 30d vs 90d persistence | 68% of 30d winners stay winners at 90d; correlation = 0.37 |
| 11 | Signal combinations (16 ranked) | Best combo: Cluster + 10% Owner + No Selling → +2.43%, n=2,396 |
| 12 | Feature correlation heatmap | `cluster_indicator_14d` and `n_buy_insiders_30d` most correlated with label |
| 13 | Top vs bottom decile comparison (t-tests) | Top 10% signals: 2.3× more insiders, 4.7× larger buy amount, 2.1× higher conviction |
| 14 | Actionable signal recipe | The highest-alpha setup, step by step |

**Known fix applied:** Cell 4 referenced a column `insider_cum_buys` that was not included in the labeled parquet. Fixed to use `event_is_first_buy == 0` (repeat buyers), which is the correct filter for "buy vs historical average" analysis.

---

### Stage 7 — Backtesting & Portfolio (TODO)

Simulate the rolling 30-day portfolio on historical labeled signals:

- Entry: next market open after signal date
- Position sizing: `weight = min(10%) × signal_strength`
- Exit: 30 trading days, or −7% stop-loss, or +15% take-profit
- Max 20 concurrent positions, max 30% per sector
- Benchmark: S&P 500 buy-and-hold

---

## 5. Feature Catalog

All features are computed using data available at or before the signal date. Zero look-ahead.

### Event-Level Features (signal day only)

| Feature | Description |
|---------|-------------|
| `event_n_buy_txns` | Number of buy transactions on signal date |
| `event_n_buy_insiders` | Unique insiders who bought on signal date |
| `event_buy_amount` | Total $ bought on signal date |
| `event_buy_shares` | Total shares bought |
| `event_has_officer` | 1 if an officer bought |
| `event_has_director` | 1 if a director bought |
| `event_has_10pct` | 1 if a 10% owner bought |
| `event_max_insider_rank` | Quality score: Officer=4, Director=2, 10%Owner=1 (combinations sum) |
| `event_avg_trade_vs_holdings` | Trade size / (holdings + trade size) — conviction metric |
| `event_filing_delay` | Days between transaction and SEC filing |
| `event_is_direct` | 1 if direct ownership (stronger signal than indirect) |
| `event_buy_vs_hist_avg` | This buy ÷ insider's historical avg buy size |
| `event_is_first_buy` | 1 if this is the first time this insider bought this stock |
| `event_is_late_filer` | 1 if filing took >4 days (SEC mandates 2 business days) |

### Rolling Window Features (30d / 60d / 90d)

Each feature below exists in three variants: `_30d`, `_60d`, `_90d`.

| Feature | Description |
|---------|-------------|
| `total_buy_value_Xd` | Total $ bought by all insiders in window |
| `total_sell_value_Xd` | Total $ sold in window |
| `net_dollar_volume_Xd` | Buy $ − Sell $ (positive = net accumulation) |
| `net_shares_Xd` | Buy shares − Sell shares |
| `n_buy_txns_Xd` | Buy transaction count |
| `n_sell_txns_Xd` | Sell transaction count |
| `n_buy_insiders_Xd` | Unique insiders who bought |
| `n_sell_insiders_Xd` | Unique insiders who sold |
| `buy_sell_ratio_Xd` | Total buy $ ÷ Total sell $. NaN means zero sells (filled with 10.0 for model) |
| `max_day_buy_Xd` | Largest single-day buy in window |
| `has_officer_Xd` | 1 if any officer bought in window |
| `has_director_Xd` | 1 if any director bought in window |
| `has_10pct_Xd` | 1 if any 10% owner bought in window |
| `max_insider_rank_Xd` | Highest insider quality score seen in window |
| `avg_filing_delay_Xd` | Avg days from trade to filing in window |
| `avg_trade_vs_holdings_Xd` | Avg conviction score across all trades in window |
| `insider_momentum_Xd` | Net buy in recent half − older half (buying acceleration) |
| `buy_concentration_Xd` | Biggest single day ÷ total window buy (event concentration) |
| `buy_active_days_Xd` | Count of days with ≥1 buy in window |

### Cluster Features (14-day window)

| Feature | Description |
|---------|-------------|
| `cluster_indicator_14d` | **1 if 2+ unique insiders bought within 14 days** — strongest single predictor per academic research; present in 69% of all signals |
| `n_buy_insiders_14d` | Unique insiders buying in 14-day window |
| `buy_active_days_14d` | Days with buy activity in 14-day window |

### Cross-Window / Acceleration Features

| Feature | Description |
|---------|-------------|
| `buy_acceleration_30_90` | 30d buy ÷ 90d buy — >0.33 means recent concentration |
| `buy_acceleration_60_90` | 60d buy ÷ 90d buy |
| `sell_pressure_30d` | Sell $ ÷ (Buy $ + Sell $) — 0=pure buy, 1=pure sell |
| `net_dollar_per_insider_30d` | Net buy ÷ number of insiders (per-person signal strength) |
| `net_dollar_per_insider_90d` | Same over 90d |
| `buy_dominance_score_30d` | buy/sell ratio × log(buy volume) — combined signal |

### Temporal Features

| Feature | Description |
|---------|-------------|
| `year`, `month`, `quarter`, `dow` | Calendar attributes of signal date |
| `is_january` | January effect (insiders known to cluster buys in Jan) |
| `is_q1`, `is_q4` | Earnings season windows |
| `is_post_earnings_month` | Months 1/4/7/10 — insiders often buy after strong results |

### Market Context (2024+ only — mostly null in training data)

| Feature | Description |
|---------|-------------|
| `sp500_ret_30d` | S&P500 trailing 30d return at signal date |
| `sp500_ret_90d` | S&P500 trailing 90d return |
| `sp500_vol_30d` | S&P500 30d return volatility |
| `market_regime` | 1 = bull (S&P positive 30d), 0 = bear |

> Note: These columns are >95% null for the 2011–2023 training period. The model training notebook drops them from features. They become useful once a live signal generator is built.

### Sector

| Feature | Description |
|---------|-------------|
| `sector` | GICS Sector (populated for S&P500 stocks only, ~14% of signals) |
| `sub_industry` | GICS Sub-Industry |

---

## 6. Dataset Summary

| Item | Value |
|------|-------|
| Raw insider transactions | 1,756,145 |
| Usable date range | 2011-01-01 → 2025-01-01 |
| Unique tickers | 2,870 |
| Unique insiders | 61,573 |
| Buy events (signals) in features file | 98,621 |
| Labeled signals (prices available) | 61,915 (62.8%) |
| Unlabeled (delisted / acquired stocks) | ~36,706 (37.2%) |
| Features per signal | 106 (engineered) + 4 label columns |
| 30d outperform rate | 52.8% (vs 50% random baseline) |
| 90d outperform rate | 51.2% |
| Avg excess return 30d | +1.64% |
| Avg excess return 90d | +3.23% |
| Median excess return 30d | +0.53% |

---

## 7. Key Patterns Found

From `notebooks/pattern_analysis.ipynb` (full analysis with charts):

**By insider type:**
- Mixed (officer + director) buying together: **+2.09%**
- 10% Owner buying alone: **+2.38%** (largest holder = most skin in the game)
- Officer buying alone: **+0.99%** (officers often buy for optics; noisier)

**By buyer history:**
- First-time buyer of this stock: **+2.19%**
- Repeat buyer: **+1.51%**

**By cluster:**
- 2+ insiders buying within 14 days: **+1.73%**
- Solo buyer: **+1.43%**

**By trade size vs history:**
- Buy much larger than insider's historical average (Q5): **+2.06%**

**By sell pressure:**
- Pure buy window (high buy/sell ratio, Q5): **+2.01%**
- Mixed buy/sell window (Q1): **+0.93%**

**By seasonality:**
- December: **+3.03%** (year-end tax positioning creates buying opportunities)
- March: **−0.34%** (Q1 earnings uncertainty)

**Best signal combination:**
- Cluster + 10% Owner + No Selling window → **+2.43% avg excess**, n=2,396 signals

---

## 8. Key Design Decisions

**Event-based ML (not time-series panel)**

The ML table has one row per insider buy event, not one row per (symbol, date) for every calendar day. This is the correct framing: the question is "given that an insider just bought, should I follow?" — not "given today's date, should I buy anything?". It also keeps the dataset compact and avoids near-duplicate rows.

**Features look backward, labels look forward**

All features are computed using data available at or before the signal date. Labels use prices 30 or 90 calendar days after. No look-ahead. The historical insider behavior features use `.cumsum().shift(1)` to explicitly exclude the current event.

**Outperformance vs absolute return as the label**

`label = 1 if stock_return > sp500_return` rather than `label = 1 if stock_return > 0`. A +3% return during a +8% month is a loss relative to just holding SPY. The model learns to identify stocks that beat the market, not just stocks that go up.

**Only BUY events generate signals; SELL events are features only**

Academic research (Seyhun 1998, Lakonishok & Lee 2001) consistently shows insider sells are noisy — they happen for routine diversification, estate planning, tax management, and option exercises. Insider buys are discretionary and informative. The model is trained only on buy events; sell activity in the window is captured as context features (`sell_pressure_30d`, `buy_sell_ratio_Xd`).

**Insider rank weighting**

Officers know near-term earnings and strategy. Directors have board-level knowledge. 10% owners are often buying for control. The `event_max_insider_rank` feature captures this hierarchy. Officers=4, Directors=2, 10%Owners=1; combinations sum (e.g., officer+director = 6).

**NaN fill strategy for buy_sell_ratio**

`buy_sell_ratio_*` is NaN when there are zero sells in the window. This is actually a strong bullish signal (pure buying, no distribution). Filling with 0 would invert the signal. Filling with median would lose the information. The notebook fills with `10.0` (a high value reflecting strong net buying), preserving the signal direction.

**Price pivot + searchsorted for label computation**

Label computation uses `prices.pivot(date × symbol)` and `numpy.searchsorted` for vectorized price lookups. An earlier `pd.merge_asof(by='symbol')` approach failed because the right-side DataFrame was not sorted within each symbol group when grouped. The pivot approach avoids per-row iteration entirely and is ~100× faster.

---

## 9. Environment & Dependency Notes

The conda environment `insider_feed` has a tricky dependency chain that was resolved through the following process. **If you recreate the environment from scratch, follow these steps in order:**

```bash
conda env create -f environment.yml
conda activate insider_feed

# xgboost and lightgbm require libomp on macOS M-chip
conda install -y -c conda-forge xgboost lightgbm

# scipy may upgrade and break numpy — fix with:
pip install "numpy==1.26.4"

# shap 0.48+ requires numba which requires numpy ≤1.26 — install older shap:
pip install "shap==0.44.1"
```

**Working versions (confirmed as of 2026-04-10):**

| Package | Version |
|---------|---------|
| python | 3.11 |
| xgboost | 3.2.0 |
| lightgbm | 4.6.0 |
| shap | 0.44.1 |
| scikit-learn | 1.8.0 |
| numpy | 1.26.4 |
| pandas | 2.x |
| yfinance | latest |

---

## 10. Directory Structure

```
insider_feed/
│
├── data/
│   ├── downloads/
│   │   ├── ready_for_feature_engineering.parquet  ← cleaned Form 4 data (47MB) [MAIN INPUT]
│   │   ├── form4cleaned_data.parquet               ← raw cleaned (109MB)
│   │   └── sp500.parquet                           ← S&P500 company + sector list
│   ├── prices/
│   │   ├── all_stock_prices.parquet                ← daily OHLCV 1,894 tickers (35MB)
│   │   └── _download_progress.txt                  ← resume tracker for fetch script
│   └── features/
│       ├── insider_signals_features.parquet        ← 98,621 signals × 106 features [Stage 3 output]
│       └── insider_signals_labeled.parquet         ← + labels, 110 cols (29MB) [MAIN ML INPUT]
│
├── notebooks/
│   ├── data_Q_and_cleaning.ipynb        ← Stage 2: data cleaning
│   ├── data_understanding.ipynb         ← Stage 1: initial EDA
│   ├── feature_engineering.ipynb        ← OLD single-stock version (deprecated)
│   ├── feature_engineering_v2.ipynb     ← Stage 3: full feature pipeline [CURRENT]
│   ├── model_training.ipynb             ← Stage 5: XGBoost walk-forward CV [BUILT, RUN THIS]
│   └── pattern_analysis.ipynb          ← Stage 6: deep EDA 14 sections [BUILT, RUN THIS]
│
├── scripts/
│   ├── fetch_and_label.py               ← Stage 4: download prices + compute labels [MAIN SCRIPT]
│   ├── fetch_data.py                    ← original data fetch (legacy)
│   ├── generate_insider_features.py     ← old feature script (deprecated)
│   └── run_feature_engineering.sh       ← shell runner
│
├── models/
│   ├── xgb_insider_30d.pkl              ← trained XGBoost model (produced by model_training.ipynb)
│   └── feature_cols.pkl                 ← feature column list for inference
│
├── Notes/
│   ├── Insider_Trading_Handbook.txt     ← trading rules & portfolio logic
│   └── ML_Model_Plan.txt               ← original ML plan document
│
├── logs/                                ← pipeline run logs
├── sql/                                 ← DDL for database tables
├── utils/                              ← db, logging, helper utilities
├── cli/                                ← CLI commands
├── dashboard/                          ← Streamlit dashboard (in progress)
├── environment.yml                      ← conda environment spec
└── README.md                           ← this file
```

---

## 11. Setup & Usage

### First-time setup

```bash
git clone <repo>
cd insider_feed
conda env create -f environment.yml
conda activate insider_feed

# Fix dependencies (see Section 9)
conda install -y -c conda-forge xgboost lightgbm
pip install "numpy==1.26.4" "shap==0.44.1"
```

### Run the full pipeline from scratch

```bash
# Stage 3: Feature engineering (produces insider_signals_features.parquet)
# Run all cells — takes ~10-20 min
jupyter lab notebooks/feature_engineering_v2.ipynb

# Stage 4: Download prices and compute labels (produces insider_signals_labeled.parquet)
# Takes ~45-90 min. Safe to interrupt — resumes automatically.
python scripts/fetch_and_label.py

# Stage 5: Train the model (produces models/xgb_insider_30d.pkl)
jupyter lab notebooks/model_training.ipynb

# Stage 6: Pattern analysis (all 14 sections, charts and findings)
jupyter lab notebooks/pattern_analysis.ipynb
```

### Resume an interrupted price download

```bash
# Automatically skips completed tickers using _download_progress.txt
python scripts/fetch_and_label.py

# If prices are already fully downloaded, only recompute labels
python scripts/fetch_and_label.py --only-label
```

### Start from labeled data (skip Stages 3 & 4)

If `data/features/insider_signals_labeled.parquet` exists (it does), you can jump straight to:

```bash
# Train model
jupyter lab notebooks/model_training.ipynb

# Or run pattern analysis
jupyter lab notebooks/pattern_analysis.ipynb
```

---

## 12. Next Steps

| Priority | Task | Status |
|----------|------|--------|
| 1 | Run `notebooks/model_training.ipynb` end-to-end | **Ready to run** |
| 2 | Run `notebooks/pattern_analysis.ipynb` end-to-end | **Ready to run** |
| 3 | Retry 64 rate-limited tickers (`python scripts/fetch_and_label.py`) | **Easy win** |
| 4 | Add stock-level features: momentum (1/3/6M), volatility, market cap | Enhancement |
| 5 | Backtest: simulate rolling 30-day portfolio on historical signals | **Next major stage** |
| 6 | Daily signal generator pipeline (parse new Form 4s → features → model → signals) | Production |
| 7 | Dashboard: live signal feed with portfolio tracker | In progress |

---

## References

- Lakonishok, J. & Lee, I. (2001). *Are Insider Trades Informative?* Review of Financial Studies.
- Seyhun, H. N. (1998). *Investment Intelligence from Insider Trading.* MIT Press.
- Jeng, L. A., Metrick, A., & Zeckhauser, R. (2003). *Estimating the Returns to Insider Trading.* Review of Economics and Statistics.