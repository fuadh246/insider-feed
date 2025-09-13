# Insider Trading ML Project Requirements (Stock-Level)

## Objective
Build a machine learning model that predicts the probability a stock (with recent insider BUY activity) will outperform the S&P 500 over the next 90 trading days.

This model will then be turned into a trading system:
- Daily parse new insider trades. 
- Aggregate into stock-level signals. 
- Predict probabilities. 
- Buy stocks with highest conviction.

## Data Sources
1. **Insider Trading Data**: SEC Form 4 filings from EDGAR.
   - Fields: Ticker, CIK, Insider Name, Transaction Date, Transaction Type (Buy/Sell), Shares, Price, Value.
2. **Stock Price Data**: Daily OHLCV data from Yahoo Finance or Alpha Vantage.
    - Fields: Date, Open, High, Low, Close, Volume.
3. **Market Data/Benchmark**: S&P 500 index data for benchmarking.
    - S&P 500 index (^GSPC) for forward returns.

## Data Preparation
Step 1: Raw Data
- Parse insider trades daily.
- Filter: only buys, exclude option exercises & penny stocks (< $5).

Step 2: Aggregate at Stock Level
- Group trades by Ticker + Date (or rolling 7-day window).
- Create features per stock:
- Total insider buy value (last 7 / 30 days).
- Number of unique insiders.
- Clustering indicator (multiple insiders within same week).
- Insider $ buys ÷ Market Cap.

Step 3: Merge with Stock Prices
- Align insider event date with stock’s price on that date.
- Compute forward stock return (30, 60, 90 days).
- Compute forward S&P return for same horizon.

Step 4: Create Labels
- Target = 1 if Stock_Return > S&P_Return, else 0.
- Example:
- Insider event on Jan 1, 2020 → stock +12%, S&P +4% → Label = 1.
- Insider event on Feb 1, 2020 → stock −3%, S&P +5% → Label = 0.


## Feature Engineering
Go to [Features.md](../notebooks/features.md)

## Model Selection

**Target (y):**

    Binary classification
    y = 1 \text{ if stock outperforms S&P in next 90 days, else 0}
**Features (X):**

    All insider + stock + benchmark features above.

## Models to Try
* Baseline: Logistic Regression (interpretable).
* Tree-based: Random Forest, XGBoost.
* Advanced: LightGBM, CatBoost (handle categorical like sector).

## Training Setup
* Historical insider + stock data: 10 years recommended.
* Train/Validation Split: Walk-forward cross-validation (never peek forward).
* Example: Train on 2011–2022, validate on 2023; Train 2011–2023, validate on 2024, etc.

## Prediction & Trading
* Each trading day:
  * Parse new insider trades.
  * Aggregate stock-level features.
  * Model outputs 𝑃(𝑦 = 1)
  * If 𝑃 ≥ 0.7: Buy stock.
  * Position size = min(10% per stock) × (P−0.5).
  * Hold max 90 days (exit earlier if: stop-loss −7% or take-profit +15%).

## Evaluation Metrics
* ML metrics: Accuracy, Precision, Recall, AUC-ROC.
* Trading metrics: CAGR, Sharpe Ratio, Max Drawdown, % of trades beating S&P.

# Deployment Plan
* Automate daily data ingestion (insider + stock prices).
* Schedule model retraining monthly with new data.
* Monitor model performance and trading returns continuously.