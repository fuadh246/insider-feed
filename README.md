# Insider Trading Activity Feed

Project to track and analyze daily insider trading activity.
## Overview: 
The system ingests historical insider trading data, stock prices, and S&P 500 index data to train a machine learning 
model that predicts the likelihood of a stock outperforming the S&P 500 over the next 30 days based on recent insider 
trading activity and stock performance. The model is retrained every 3-6 months with new data to adapt to market 
changes.

----------------------------------------------------------------

                   ┌──────────────────────────────┐
                   │      Historical Data         │
                   │  (10+ years: insider trades, │
                   │   stock prices, S&P)         │
                   └───────────────┬──────────────┘
                                   │
              ┌────────────────────┴───────────────────┐
              │                                        │
              ▼                                        ▼
        ┌───────────────┐                     ┌─────────────────┐
        │ Initial Model │                     │ Backtesting &   │
        │ Training      │                     │ Validation      │
        │ (train on     │                     │ (simulate       │
        │ 10+ years)    │                     │ rolling trades) │
        └─────┬─────────┘                     └─────────────────┘
              │                                         ▲
              │                                         │
              ▼                                         │
        ┌───────────────┐                               │
        │ Daily Features│                               │
        │ Generation    │<───────────── Recent 30–90 d ─┘
        │ (rolling 7–30d│
        │ aggregation)  │
        └─────┬─────────┘
              │
              ▼
        ┌────────────────┐
        │ Model Inference│
        │ (predict prob  │
        │ stock > S&P)   │
        └─────┬──────────┘
              │
              ▼
        ┌────────────────┐
        │ Trading Signals│
        │ (Buy if P>0.7) │
        │ Portfolio      │
        │ Management     │
        └────────────────┘
              │
              ▼
        ┌────────────────┐
        │ End-of-Day /   │
        │ Rolling 30d    │
        │ Updates        │
        └────────────────┘
              │
              ▼
        ┌───────────────┐
        │ Retraining /  │
        │ Model Updates │
        │ every 3–6 mo  │
        └───────────────┘

----------------------------------------------------------------


## Technical Stack
* **Python**: pandas, numpy, scikit-learn, xgboost, backtrader.
* **Data**: SEC EDGAR, Yahoo Finance API.
* **Storage**: SQLite/Postgres for structured data.
* **Deployment**: Local cron job
* **Notifications**: smtplib (email-to-SMS gateway).
* **Visualization**: matplotlib, seaborn.