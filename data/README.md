# Datasets

All data were gathered from **Yahoo Finance** with the `yfinance` Python library (daily prices adjusted for dividends and splits).

| Ticker | Asset | Asset class |
|---|---|---|
| SPY | SPDR S&P 500 ETF | US equity |
| TLT | iShares 20+ Year Treasury Bond ETF | US government bonds |
| GLD | SPDR Gold Shares | Gold (commodity) |
| ^NSEI (file name `NSEI`) | Nifty 50 index | Indian equity |

## `objective1/` – price forecasting with a fixed train/test split
One CSV per asset, columns:

| Column | Meaning |
|---|---|
| `date` | Trading day (YYYY-MM-DD) |
| `price` | Daily adjusted closing price |

Period 2 Jan 2018 – 30 Dec 2024. 1,760 rows (SPY, TLT, GLD) and 1,722 rows (Nifty 50).
Chronological 80/20 split: 1,408 / 352 days (1,377 / 345 for Nifty 50).

## `objective2/` – sliding-window price and volatility forecasting
One CSV per asset (`<TICKER>_ohlc.csv`), columns:

| Column | Meaning |
|---|---|
| `date` | Trading day (YYYY-MM-DD) |
| `Open`, `High`, `Low`, `Close` | Daily adjusted open, high, low and close prices |

Period 4 Jan 2010 – 31 Dec 2025. 4,024 rows (SPY, TLT, GLD) and 3,929 rows (Nifty 50).
2010–2017 is used only as history for the first training windows; the walk-forward test period is Jan 2018 – Dec 2025.
`download_date.txt` records when the data were gathered.

Derived inside the code (not stored): daily log returns, Garman–Klass volatility (from Open/High/Low/Close) and HMM regimes.

## Terms of use
The prices are Yahoo Finance data, shared here only so that the thesis results can be reproduced for **academic, non-commercial use**.
Yahoo Finance's terms apply. To gather the data yourself, delete the CSVs: the Objective 2 script downloads them again with `yfinance`
(values can differ slightly, because Yahoo revises adjusted prices over time).
