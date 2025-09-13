# FeaturesFeature Engineering
## This are the main features used in insider trading models. Additional features can be engineered based on specific hypotheses or data availability.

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

| Feature        -        | Value       |
| ------------------------- | ----------- |
| net\_dollar\_volume\_90d  | \$3,200,000 |
| net\_shares\_90d          | +120,000    |
| unique\_insiders\_90d     | 4           |
| buy\_to\_sell\_ratio\_90d | 5.6         |
| max\_single\_buy          | \$1,000,000 |
| cluster\_activity         | 1 (yes)     |
| recency\_days             | 3           |
| trade\_vs\_volume         | 0.15        |
| market\_cap               | \$2.5B      |
| sector                    | Tech        |
| volatility\_30d           | 0.32        |
| momentum\_1m              | -7%         |
| momentum\_3m              | -15%        |
| rel\_strength\_sector     | 0.85        |
| avg\_daily\_volume        | \$50M       |
| sp500\_return\_30d        | +2%         |
| vix\_level                | 18          |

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
Forward Return\_90d = (Price\_t+90d − Price\_t) ÷ Price\_t

# NOTE
Stock-Level Data Aggregation Example

| Date       | Ticker | Insider Name  | CIK       | Transaction | Shares | Price | Value       |
| ---------- | ------ | ------------- | --------- | ----------- | ------ | ----- | ----------- |
| 2020-01-10 | AAPL   | Tim Cook      | 123456789 | Buy         | 10,000 | \$300 | \$3,000,000 |
| 2020-01-12 | AAPL   | Luca Maestri  | 987654321 | Buy         | 5,000  | \$305 | \$1,525,000 |
| 2020-01-15 | MSFT   | Satya Nadella | 567891234 | Buy         | 20,000 | \$150 | \$3,000,000 |
| 2020-01-20 | AAPL   | Tim Cook      | 123456789 | Sell        | 2,000  | \$310 | \$620,000   |
After aggregation, your dataset looks like this (one row per stock per window):

| Date       | Ticker | total\_buy\_value | num\_unique\_insiders | buy\_value\_to\_mcap | cluster\_flag | ... |
| ---------- | ------ | ----------------- | --------------------- | -------------------- | ------------- | --- |
| 2020-01-10 | AAPL   | 4,525,000         | 2                     | 0.03%                | 1             | ... |
| 2020-01-15 | MSFT   | 3,000,000         | 1                     | 0.01%                | 0             | ... |
Merge With Stock Returns:

| Date       | Ticker | total\_buy\_value | num\_unique\_insiders | buy\_value\_to\_mcap | cluster\_flag | stock\_90d\_return | sp500\_90d\_return | Label |
| ---------- | ------ | ----------------- | --------------------- | -------------------- | ------------- | ------------------ | ------------------ | ----- |
| 2020-01-10 | AAPL   | 4,525,000         | 2                     | 0.03%                | 1             | +12%               | +4%                | 1     |
| 2020-01-15 | MSFT   | 3,000,000         | 1                     | 0.01%                | 0             | −3%                | +5%                | 0     |
