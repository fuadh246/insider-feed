# FeaturesFeature Engineering

## Insider Transactions Data Dictionary

| Column Name               | Data Type | Description                                                                          |
| ------------------------- | --------- | ------------------------------------------------------------------------------------ |
| accession_number          | String    | Unique identifier assigned to each SEC filing. Links all related tables.             |
| issuertradingsymbol       | String    | Ticker symbol of the issuer's security.                                              |
| issuername                | String    | Full legal name of the issuer company.                                               |
| filing_date               | Datetime  | Date and time when the SEC filing was submitted.                                     |
| period_of_report          | Datetime  | The end date of the reporting period covered by the filing.                          |
| rptownercik               | String    | Central Index Key (CIK) of the reporting owner (insider).                            |
| rptownername              | String    | Full name of the reporting owner.                                                    |
| rptowner_relationship     | String    | Relationship of the reporting owner to the issuer (e.g., officer, director).         |
| txn_kind                  | String    | Type of transaction (e.g., purchase, sale).                                          |
| nonderiv_trans_sk         | String    | Surrogate key for non-derivative transactions. Uniquely identifies each transaction. |
| deriv_trans_sk            | String    | Surrogate key for derivative transactions. Uniquely identifies each transaction.     |
| security_title            | String    | Title or class of the security involved (e.g., common stock, options).               |
| trans_date                | Datetime  | Date when the transaction occurred.                                                  |
| trans_code                | String    | Code representing the type of transaction (e.g., A for acquisition, S for sale).     |
| trans_acquired_disp_cd    | String    | Code indicating whether the transaction involved acquisition or disposition.         |
| trans_shares              | Float64   | Number of shares involved in the transaction.                                        |
| trans_pricepershare       | Float64   | Price per share at which the transaction occurred.                                   |
| trans_total_value         | Float64   | Total monetary value of the transaction.                                             |
| shrs_ownd_folwng_trans    | Float64   | Number of shares owned by the insider following the transaction.                     |
| valu_ownd_folwng_trans    | Float64   | Monetary value of shares owned following the transaction.                            |
| direct_indirect_ownership | String    | Indicates whether the ownership is direct or indirect.                               |

## This are the main features used in insider trading models. Additional features can be engineered based on specific hypotheses or data availability.

### Summary Table for NONDERIV and DERIV

| Table            | Transaction / Holding | Type                           | Must use for insider feed?             |
| ---------------- | --------------------- | ------------------------------ | -------------------------------------- |
| NONDERIV_TRANS   | Transaction           | Stock (non-derivative)         | **Yes (v1)**                           |
| NONDERIV_HOLDING | Holding               | Stock (non-derivative)         | Optional (I don't have the data)       |
| DERIV_TRANS      | Transaction           | Derivative (options, warrants) | Optional (only if I track derivatives) |
| DERIV_HOLDING    | Holding               | Derivative                     | Optional (I don't have the data)       |

### 1. Features (Inputs to the Model)

- These capture insider activity over rolling windows (30, 60, 90 days).
- Net Insider Dollar Volume = (sum of $ buys – sum of $ sells).
- Net Shares Bought/Sold = total buys – total sells.
- Number of Distinct Insiders = unique CIKs trading the stock.
- Buy-to-Sell Ratio = total $ buys ÷ total $ sells.
- Max Single Buy Size = largest individual insider purchase.
- Cluster Indicator = 1 if ≥2 insiders bought within 14 days.
- Recency = days since last insider buy.
- Trade Size vs Holdings = (trade size ÷ insider’s reported holdings).
- Trade Size vs Daily Volume = (shares traded ÷ avg daily volume).

### 2. Stock Context Features

- These describe the stock itself (financial + technical).
- Market Cap (log scale often helps).
- Sector / Industry (categorical feature).
- Volatility = std dev of daily returns (30/60 days).
- Momentum (Returns) = trailing returns before the insider trade (1M, 3M).
- Relative Strength vs Sector = stock return ÷ sector ETF return.
- Liquidity = avg daily trading volume (shares or $).
- Valuation Ratios (if available): P/E, P/B, EV/EBITDA.

### 3. Market Environment Features

- Optional, but helps account for macro effects.
- Market Regime (S&P 500 1M return, VIX index).
- Interest Rate level (Fed Funds rate, if available).
- Sector Momentum (sector ETF trailing returns).

## Example Feature Set for One Insider Event

Suppose insiders bought stock XYZ on Jan 1, 2024.

| Feature -             | Value       |
| --------------------- | ----------- |
| net_dollar_volume_90d | \$3,200,000 |
| net_shares_90d        | +120,000    |
| unique_insiders_90d   | 4           |
| buy_to_sell_ratio_90d | 5.6         |
| max_single_buy        | \$1,000,000 |
| cluster_activity      | 1 (yes)     |
| recency_days          | 3           |
| trade_vs_volume       | 0.15        |
| market_cap            | \$2.5B      |
| sector                | Tech        |
| volatility_30d        | 0.32        |
| momentum_1m           | -7%         |
| momentum_3m           | -15%        |
| rel_strength_sector   | 0.85        |
| avg_daily_volume      | \$50M       |
| sp500_return_30d      | +2%         |
| vix_level             | 18          |

### Target Label

Now, assign the target:

- Look at XYZ’s forward return vs S&P 500 after 90 days.
- If XYZ = +12%, S&P = +4% → outperform = label = 1.
- If XYZ = +5%, S&P = +6% → underperform = label = 0.

### Formula to calculate forward return

Forward Return = (Price at future date − Price at event date) ÷ Price at event date
\[
\text{Forward Return} = \frac{\text{Price at future date} - \text{Price at event date}}{\text{Price at event date}}
\]
Example (90-day forward return):
Forward Return_90d = (Price_t+90d − Price_t) ÷ Price_t

# NOTE

Stock-Level Data Aggregation Example

| Date       | Ticker | Insider Name  | CIK       | Transaction | Shares | Price | Value       |
| ---------- | ------ | ------------- | --------- | ----------- | ------ | ----- | ----------- |
| 2020-01-10 | AAPL   | Tim Cook      | 123456789 | Buy         | 10,000 | \$300 | \$3,000,000 |
| 2020-01-12 | AAPL   | Luca Maestri  | 987654321 | Buy         | 5,000  | \$305 | \$1,525,000 |
| 2020-01-15 | MSFT   | Satya Nadella | 567891234 | Buy         | 20,000 | \$150 | \$3,000,000 |
| 2020-01-20 | AAPL   | Tim Cook      | 123456789 | Sell        | 2,000  | \$310 | \$620,000   |

After aggregation, your dataset looks like this (one row per stock per window):

| Date       | Ticker | total_buy_value | num_unique_insiders | buy_value_to_mcap | cluster_flag | ... |
| ---------- | ------ | --------------- | ------------------- | ----------------- | ------------ | --- |
| 2020-01-10 | AAPL   | 4,525,000       | 2                   | 0.03%             | 1            | ... |
| 2020-01-15 | MSFT   | 3,000,000       | 1                   | 0.01%             | 0            | ... |

Merge With Stock Returns:

| Date       | Ticker | total_buy_value | num_unique_insiders | buy_value_to_mcap | cluster_flag | stock_90d_return | sp500_90d_return | Label |
| ---------- | ------ | --------------- | ------------------- | ----------------- | ------------ | ---------------- | ---------------- | ----- |
| 2020-01-10 | AAPL   | 4,525,000       | 2                   | 0.03%             | 1            | +12%             | +4%              | 1     |
| 2020-01-15 | MSFT   | 3,000,000       | 1                   | 0.01%             | 0            | −3%              | +5%              | 0     |
