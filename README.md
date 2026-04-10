# Insider Feed — ML Trading System

Predict which stocks will outperform the S&P 500 after insider buying activity, using SEC Form 4 filings as the signal source. The end goal is a rolling 30-day portfolio that trades on ML-generated buy signals.

---

## Table of Contents

1. [Project Goal](#1-project-goal)
2. [Architecture Overview](#2-architecture-overview)
3. [Data Sources](#3-data-sources)
4. [Pipeline Stages](#4-pipeline-stages)
   - [Stage 1 — Raw Data Collection](#stage-1--raw-data-collection)
   - [Stage 2 — Data Cleaning](#stage-2--data-cleaning)
   - [Stage 3 — Feature Engineering](#stage-3--feature-engineering)
   - [Stage 4 — Price Download & Labeling](#stage-4--price-download--labeling)
   - [Stage 5 — Model Training](#stage-5--model-training-todo)
   - [Stage 6 — Backtesting & Portfolio](#stage-6--backtesting--portfolio-todo)
5. [Feature Catalog](#5-feature-catalog)
6. [Dataset Summary](#6-dataset-summary)
7. [Key Design Decisions](#7-key-design-decisions)
8. [Directory Structure](#8-directory-structure)
9. [Setup & Usage](#9-setup--usage)
10. [Next Steps](#10-next-steps)

---

## 1. Project Goal

Build a machine learning system that:

1. Parses SEC Form 4 insider buying events daily
2. Computes ~90 features describing the quality and context of that buying activity
3. Runs an ML model to output `P(stock outperforms S&P500 in next 30–90 days)`
4. Generates BUY signals for stocks where `P ≥ 0.70`
5. Manages a rolling 30-day portfolio: enter at open next day, exit after 30 trading days (or at −7% stop-loss / +15% take-profit)

**Benchmark:** Beat S&P 500 on a risk-adjusted basis (Sharpe Ratio > 1.0, positive CAGR).

---

## 2. Architecture Overview

```
SEC EDGAR Form 4 Filings
         │
         ▼
  Raw Parquet (1.76M rows)
  ready_for_feature_engineering.parquet
         │
         ▼
  Feature Engineering (feature_engineering_v2.ipynb)
  ┌─────────────────────────────────┐
  │ Rolling 30/60/90d insider stats │
  │ Insider quality & clustering    │
  │ Historical behavior per insider │
  │ Temporal & cross-window ratios  │
  └─────────────────────────────────┘
         │
         ▼
  insider_signals_features.parquet (98,621 buy events × 106 features)
         │
  +──────────────────────────────────+
  │  Price Download (fetch_and_label) │
  │  yfinance → 1,894 tickers        │
  │  2010–2025 daily OHLCV           │
  +──────────────────────────────────+
         │
         ▼
  insider_signals_labeled.parquet (61,915 labeled × 110 columns)
  label_30d / label_90d = 1 if stock outperformed S&P500
         │
         ▼
  XGBoost Model (walk-forward CV)  ← TODO
         │
         ▼
  Daily Signal Generator           ← TODO
         │
         ▼
  Rolling Portfolio Tracker        ← TODO
```

---

## 3. Data Sources

| Source | Description | File |
|--------|-------------|------|
| SEC EDGAR Form 4 | Insider transactions (buy/sell) from 2011–2024 | `data/downloads/ready_for_feature_engineering.parquet` |
| S&P 500 Constituent List | 503 companies with GICS sector / sub-industry | `data/downloads/sp500.parquet` |
| Yahoo Finance (yfinance) | Daily OHLCV for 1,894 tickers, 2010–2025 | `data/prices/all_stock_prices.parquet` |

### Form 4 Data Schema

| Column | Type | Description |
|--------|------|-------------|
| `issuertradingsymbol` | str | Ticker symbol |
| `rptownercik` | str | Insider's SEC CIK (unique ID) |
| `rptownername` | str | Insider's name |
| `rptowner_relationship` | str | Role: Officer / Director / TenPercentOwner |
| `trans_date` | datetime | Date transaction occurred |
| `trans_category` | str | `Buy` or `Sell` |
| `trans_shares` | float | Number of shares traded |
| `trans_pricepershare` | float | Price per share |
| `trans_total_value` | float | Total dollar value of trade |
| `shrs_ownd_folwng_trans` | float | Shares held by insider after trade |
| `filing_date` | datetime | Date SEC filing was submitted |
| `direct_indirect_ownership` | str | `D` = direct, `I` = indirect |

---

## 4. Pipeline Stages

### Stage 1 — Raw Data Collection

**Status: Complete**

SEC Form 4 data was downloaded in bulk from EDGAR structured data sets, cleaned, and stored as a single Parquet file.

- **1,756,145** total transactions
- **2,870** unique tickers
- **61,573** unique insiders
- Date range: 2011–2024 (usable; extreme dates filtered)
- Split: ~75% Sells, ~25% Buys (normal — insiders sell for diversification, buy with conviction)

**Relevant files:**
- `data/downloads/ready_for_feature_engineering.parquet`
- `notebooks/data_Q_and_cleaning.ipynb`
- `sql/DDL_form4_trades.sql`

---

### Stage 2 — Data Cleaning

**Status: Complete**

Performed in `notebooks/data_Q_and_cleaning.ipynb`:

- Removed extreme dates (pre-2011, post-2025)
- Dropped nulls on `trans_date`, `issuertradingsymbol`, `rptownercik`
- Filled zero for missing `trans_shares`, `trans_pricepershare`, `trans_total_value`
- Validated `trans_category` (Buy / Sell only)
- Output: `data/downloads/ready_for_feature_engineering.parquet`

---

### Stage 3 — Feature Engineering

**Status: Complete**

**File:** `notebooks/feature_engineering_v2.ipynb`

**Design decision: Event-based, not time-series.**

Each row in the output table = one buy signal: a `(symbol, date)` where at least one insider purchased stock. This is the natural ML framing — the signal is triggered by the event, not the calendar.

**Approach:** Vectorized pandas rolling windows (not Python loops). Daily aggregation per symbol first, then time-indexed `groupby.rolling()`. Processes all 2,870 symbols in a single pass.

**Output:** `data/features/insider_signals_features.parquet`
- **98,621** buy-event rows
- **106** features across 8 categories (see [Feature Catalog](#5-feature-catalog))

---

### Stage 4 — Price Download & Labeling

**Status: Complete**

**File:** `scripts/fetch_and_label.py`

**Step 1 — Download:**
- Fetches daily adjusted close prices from Yahoo Finance for all tickers
- Batches of 100 tickers, 2-second sleep between batches (rate limit safe)
- Fully resumable: tracks completed tickers in `data/prices/_download_progress.txt`
- Saves intermediate checkpoints every 10 batches
- Downloaded: **1,894 symbols**, **6.2M rows**, 2010–2025

**Step 2 — Label Computation:**

For each buy event `(symbol, date)`:

```
entry_price  = stock close on or before signal_date
exit_price   = stock close on or after signal_date + N days

stock_return_Nd  = (exit_price - entry_price) / entry_price
sp500_return_Nd  = same calculation on ^GSPC

excess_return_Nd = stock_return_Nd - sp500_return_Nd
label_Nd         = 1 if excess_return_Nd > 0 else 0
```

Uses vectorized `searchsorted` on a price pivot table (date × symbol) — fast and avoids per-row lookups.

**Output:** `data/features/insider_signals_labeled.parquet`

**Results:**

| Metric | 30-day | 90-day |
|--------|--------|--------|
| Labeled signals | 61,915 (62.8%) | 61,913 (62.8%) |
| Outperform rate | **52.8%** | **51.2%** |
| Avg excess return | **+1.64%** | **+3.23%** |

> The avg excess return of +1.64% (30d) and +3.23% (90d) confirms the insider signal is real. This matches academic literature (Lakonishok & Lee 2001, Seyhun 1998). The ML model's job is to identify *which* insider buys are most predictive.

**Coverage notes:**
- ~900 missing symbols are delisted/acquired companies (ABMD → J&J, XLNX → AMD, etc.) — prices genuinely unavailable
- 64 tickers were rate-limited on last batch — retry by rerunning the script

**To retry rate-limited tickers:**
```bash
python scripts/fetch_and_label.py        # resumes automatically
python scripts/fetch_and_label.py --only-label  # if prices already done, just recompute labels
```

---

### Stage 5 — Model Training (TODO)

**File:** `notebooks/model_training.ipynb` *(to be built)*

**Plan:**
- **Target:** `label_30d` (primary), `label_90d` (secondary)
- **Features:** All 90 numeric features from Stage 3 (excluding labels, identifiers, sector strings)
- **Model:** XGBoost binary classifier
- **Validation:** Walk-forward cross-validation (no look-ahead)
  - Fold 1: Train 2011–2018, Validate 2019
  - Fold 2: Train 2011–2019, Validate 2020
  - Fold 3: Train 2011–2020, Validate 2021
  - ... continuing through 2024

**Evaluation metrics:**
- ML: AUC-ROC, Precision, Recall, F1
- Trading: Sharpe Ratio, CAGR, Max Drawdown, % of trades beating S&P

---

### Stage 6 — Backtesting & Portfolio (TODO)

**Plan:**
- Simulate the rolling 30-day portfolio on historical signals
- Entry: next market open after signal
- Position sizing: `weight = min(10%) × (P_model − 0.5)`
- Exit: 30 trading days, or −7% stop-loss, or +15% take-profit
- Max 20 concurrent positions, max 30% per sector

---

## 5. Feature Catalog

All features are computed at the time of the buy signal — no future data leaks in.

### Event-Level Features (what happened on this specific day)

| Feature | Description |
|---------|-------------|
| `event_n_buy_txns` | Number of buy transactions on signal date |
| `event_n_buy_insiders` | Unique insiders who bought on signal date |
| `event_buy_amount` | Total $ bought on signal date |
| `event_buy_shares` | Total shares bought on signal date |
| `event_has_officer` | 1 if an officer bought |
| `event_has_director` | 1 if a director bought |
| `event_has_10pct` | 1 if a 10% owner bought |
| `event_max_insider_rank` | Quality score: Officer=4, Director=2, 10%Owner=1 |
| `event_avg_trade_vs_holdings` | Trade size / (holdings + trade size) — conviction |
| `event_filing_delay` | Days between transaction and SEC filing |
| `event_is_direct` | 1 if direct ownership (stronger signal than indirect) |
| `event_buy_vs_hist_avg` | This buy ÷ insider's historical avg buy size |
| `event_is_first_buy` | 1 if first time this insider bought this stock |
| `event_is_late_filer` | 1 if filing took >4 days (SEC requires 2 business days) |

### Rolling Window Features (30d / 60d / 90d)

Each feature exists in three variants: `_30d`, `_60d`, `_90d`.

| Feature | Description |
|---------|-------------|
| `total_buy_value_Xd` | Total $ bought by all insiders in window |
| `total_sell_value_Xd` | Total $ sold in window |
| `net_dollar_volume_Xd` | Buy $ − Sell $ (positive = net buying) |
| `net_shares_Xd` | Buy shares − Sell shares |
| `n_buy_txns_Xd` | Number of buy transactions |
| `n_sell_txns_Xd` | Number of sell transactions |
| `n_buy_insiders_Xd` | Unique insiders who bought |
| `n_sell_insiders_Xd` | Unique insiders who sold |
| `buy_sell_ratio_Xd` | Total buy $ ÷ Total sell $ |
| `max_day_buy_Xd` | Largest single-day buy amount |
| `has_officer_Xd` | 1 if any officer bought in window |
| `has_director_Xd` | 1 if any director bought in window |
| `has_10pct_Xd` | 1 if any 10% owner bought in window |
| `max_insider_rank_Xd` | Best insider quality seen in window |
| `avg_filing_delay_Xd` | Avg days from trade to filing |
| `avg_trade_vs_holdings_Xd` | Avg conviction score across all trades |
| `insider_momentum_Xd` | Net buy in recent half − older half (acceleration) |
| `buy_concentration_Xd` | Biggest single day ÷ total window buy |
| `buy_active_days_Xd` | Days with at least one buy in window |

### Cluster Feature (14-day window)

| Feature | Description |
|---------|-------------|
| `cluster_indicator_14d` | **1 if 2+ insiders bought within 14 days** — strongest single predictor per academic research |
| `n_buy_insiders_14d` | Unique insiders buying in 14-day window |
| `buy_active_days_14d` | Days with buy activity in 14-day window |

### Cross-Window / Acceleration Features

| Feature | Description |
|---------|-------------|
| `buy_acceleration_30_90` | 30d buy ÷ 90d buy — >0.33 means buying concentrated recently |
| `buy_acceleration_60_90` | 60d buy ÷ 90d buy |
| `sell_pressure_30d` | Sell $ ÷ (Buy $ + Sell $) — 0=pure buy, 1=pure sell |
| `net_dollar_per_insider_30d` | Net buy ÷ number of insiders (signal strength per person) |
| `net_dollar_per_insider_90d` | Same over 90d |
| `buy_dominance_score_30d` | Combined score: buy/sell ratio × log(buy volume) |

### Historical Insider Behavior

| Feature | Description |
|---------|-------------|
| `insider_cum_buys` | How many times this insider has bought historically |
| `insider_cum_buy_value` | Total $ this insider has bought historically |
| `insider_avg_buy_value_hist` | Their historical average buy size |
| `buy_vs_hist_avg` | This event's buy ÷ their historical average |
| `days_since_insider_last_buy` | Days since this insider last bought this stock |
| `is_first_buy_this_stock` | First ever purchase of this stock by this insider |

### Temporal Features

| Feature | Description |
|---------|-------------|
| `year`, `month`, `quarter`, `dow` | Calendar attributes |
| `is_january` | January effect (insiders known to buy more in Jan) |
| `is_q1`, `is_q4` | Earnings season windows |
| `is_post_earnings_month` | Months 1/4/7/10 (post earnings — insiders often buy after good results) |

### Market Context (2024+ only)

| Feature | Description |
|---------|-------------|
| `sp500_ret_30d` | S&P500 trailing 30d return at signal date |
| `sp500_ret_90d` | S&P500 trailing 90d return |
| `sp500_vol_30d` | S&P500 30d return volatility (market stress indicator) |
| `market_regime` | 1 = bull (S&P positive 30d), 0 = bear |

### Sector

| Feature | Description |
|---------|-------------|
| `sector` | GICS Sector (for S&P500 stocks) |
| `sub_industry` | GICS Sub-Industry |

---

## 6. Dataset Summary

| Item | Value |
|------|-------|
| Raw insider transactions | 1,756,145 |
| Usable date range | 2011-01-01 → 2025-01-01 |
| Unique tickers | 2,870 |
| Unique insiders | 61,573 |
| Buy events (signals) | 98,621 |
| Labeled signals | 61,915 (62.8%) |
| Features per signal | 106 |
| Outperform rate (30d) | 52.8% |
| Outperform rate (90d) | 51.2% |
| Avg excess return (30d) | +1.64% |
| Avg excess return (90d) | +3.23% |

---

## 7. Key Design Decisions

**Event-based ML (not time-series panel)**

The ML table has one row per insider buy event, not one row per (symbol, date) for all calendar days. This avoids inflating the dataset with near-identical rows on days with no activity, and frames the problem correctly: "given that an insider just bought, should I follow?"

**Features look backward, labels look forward**

All features are computed using data available at or before the signal date. Labels use prices 30 or 90 calendar days after. No look-ahead bias.

**Outperformance vs absolute return as label**

`label = 1 if stock_return > sp500_return` rather than `label = 1 if stock_return > 0`. This controls for the market environment — a +3% return during a +8% market month is actually bad. The model learns to find stocks that beat the market, which is the actual trading goal.

**Only BUY signals used for trading; SELL signals used as features only**

Academic research consistently shows insider sells are noisy (often routine diversification, estate planning, option exercises). Insider buys are much more informative. The model is trained only on buy events; insider sell activity in the window is captured as a feature (`sell_pressure_30d`, `buy_sell_ratio_Xd`) but does not generate short signals.

**Insider rank weighting**

Officers (who know strategy and near-term earnings) are weighted higher than directors (board-level knowledge) who outrank 10% owners (often buying for control). This is captured in `insider_rank` and `max_insider_rank_Xd`.

---

## 8. Directory Structure

```
insider_feed/
│
├── data/
│   ├── downloads/
│   │   ├── ready_for_feature_engineering.parquet  # cleaned Form 4 data (47MB)
│   │   ├── form4cleaned_data.parquet               # raw cleaned data (109MB)
│   │   └── sp500.parquet                           # S&P500 company list
│   ├── prices/
│   │   ├── all_stock_prices.parquet                # daily OHLCV, 1,894 tickers (35MB)
│   │   └── _download_progress.txt                  # resume tracker
│   └── features/
│       ├── insider_signals_features.parquet        # 98,621 signals × 106 features (26MB)
│       ├── insider_signals_labeled.parquet         # + labels, 110 cols (29MB) ← main ML input
│       └── insider_signals_sample.csv              # 5,000 row sample
│
├── notebooks/
│   ├── data_Q_and_cleaning.ipynb       # data cleaning
│   ├── data_understanding.ipynb        # EDA
│   ├── feature_engineering.ipynb       # old version (single stock, deprecated)
│   ├── feature_engineering_v2.ipynb    # current feature pipeline (all 2,870 symbols)
│   └── features.md                     # feature documentation
│
├── scripts/
│   ├── fetch_and_label.py              # download prices + compute ML labels
│   ├── fetch_data.py                   # original data fetch
│   ├── generate_insider_features.py    # old feature script (deprecated)
│   └── run_feature_engineering.sh      # shell runner
│
├── models/
│   └── Insider Trading ML Project Requirements (Stock-Level).md
│
├── Notes/
│   ├── Insider_Trading_Handbook.txt    # trading rules & portfolio logic
│   └── ML_Model_Plan.txt              # original ML plan
│
├── logs/                               # pipeline run logs
├── sql/                                # DDL for database tables
├── utils/                              # db, logging, helpers
├── cli/                                # CLI commands
├── dashboard/                          # Streamlit dashboard
├── environment.yml                     # conda environment
└── README.md                           # this file
```

---

## 9. Setup & Usage

### Environment

```bash
conda env create -f environment.yml
conda activate insider_feed
```

### Run the full pipeline from scratch

```bash
# Step 1: Feature engineering (produces insider_signals_features.parquet)
jupyter notebook notebooks/feature_engineering_v2.ipynb
# Run all cells — takes ~10-20 min for all 2,870 symbols

# Step 2: Download prices and compute labels (produces insider_signals_labeled.parquet)
python scripts/fetch_and_label.py
# Takes ~45-90 min (yfinance rate limited). Safe to interrupt and rerun.

# Step 3: Model training — TODO
jupyter notebook notebooks/model_training.ipynb

# Step 4: Generate daily signals — TODO
python scripts/generate_feed.py
```

### Resume an interrupted price download

```bash
python scripts/fetch_and_label.py
# Automatically skips completed tickers from _download_progress.txt

# If prices already downloaded, only recompute labels
python scripts/fetch_and_label.py --only-label
```

---

## 10. Next Steps

| Priority | Task | Status |
|----------|------|--------|
| 1 | Model training notebook (XGBoost + walk-forward CV) | **TODO** |
| 2 | Feature importance analysis | **TODO** |
| 3 | Backtest: simulate rolling 30-day portfolio | **TODO** |
| 4 | Daily signal generator pipeline | **TODO** |
| 5 | Add stock-level features (momentum, volatility, market cap) | TODO |
| 6 | Retry 64 rate-limited tickers from price download | TODO |
| 7 | Dashboard: live signal feed with portfolio tracker | In progress |

---

## References

- Lakonishok, J. & Lee, I. (2001). *Are Insider Trades Informative?* Review of Financial Studies.
- Seyhun, H. N. (1998). *Investment Intelligence from Insider Trading.* MIT Press.
- Jeng, L. A., Metrick, A., & Zeckhauser, R. (2003). *Estimating the Returns to Insider Trading.* Review of Economics and Statistics.
