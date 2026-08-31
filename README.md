# StockAI

A collection of experimental Python scripts for short-horizon stock price prediction. Each script pulls historical market data from Yahoo Finance with [`yfinance`](https://github.com/ranaroussi/yfinance), builds a feature matrix from raw OHLCV bars, and fits either a linear regression or an XGBoost regressor to predict a future price point. Every script is standalone and self-contained — run it directly and it prints a mean squared error (and, for the XGBoost scripts, a feature-importance plot).

## Requirements

- Python 3.9+
- `yfinance`, `pandas`, `scikit-learn`, `xgboost`, `matplotlib`

```bash
pip install yfinance pandas scikit-learn xgboost matplotlib
```

## Usage

Each file runs on its own with no arguments:

```bash
python Open_Model.py
```

Tickers, bar interval, and lookback window are set as variables near the top of each script (e.g. `ticker = "AAPL"`, `interval = "1h"`, `days_back = 729`). Edit those to change what gets modeled. Note that Yahoo Finance limits intraday history — roughly 730 days for `1h` bars and 30 days for `1m` bars — which is why the minute-level scripts download in ~7-day chunks and stitch the results together.

## The two model families

### `Open_*` / `Hour_*` — next-bar models

These treat each **hourly OHLCV bar as one training row** and predict a single price field of the **following** bar. Bars are grouped in blocks of 7 (about one trading day), and within each block row *i* is paired with the target from row *i+1*.

The suffix indicates which price field is being predicted:

| Script | Target | Tickers |
|---|---|---|
| `Open_ModelC.py` | next bar's **Close** | AAPL |
| `Open_Model.py` | next bar's **High** | AAPL |
| `Open_ModelL.py` | next bar's **Low** | AAPL |
| `Open_ModelO.py` | next bar's **Open** | AAPL |
| `Open_Model_Mult.py` | next bar's High | AAPL + MSFT, stacked |
| `Open_Model_Mult_OHE.py` | next bar's High | AAPL, MSFT, AMZN + one-hot ticker column |
| `Open_ModelO_Mult_OHE.py` | next bar's Open | AAPL, MSFT, AMZN + one-hot ticker column |
| `Hour_Model.py` | (data prep only — builds and describes X/y, no model fit) | MSFT |

`_Mult` variants concatenate rows from several tickers into one pooled training set. `_OHE` variants additionally one-hot encode the ticker so the model can tell the symbols apart. All of them use the same `XGBRegressor` configuration: 1000 shallow trees, `learning_rate=0.01`, subsampling and L1/L2 regularization.

Targets are selected by column position on the frame `yfinance` returns, where the fields come back in the order Close, High, Low, Open, Volume.

### `TA_*` — intraday shape models

These reshape the day into a **grid of prices by time of day** — pivoting so each row is one date and each column is one minute (or hour) of the session — then use a window of that day's prices as features to predict a later price.

| Script | Features | Target | Model |
|---|---|---|---|
| `TA_Model.py` | all hourly Opens in the day except the last | the day's final hourly Open | LinearRegression |
| `TA_Model_1.py` | five overlapping 60-minute windows of Opens per day | that day's max High between 15:00–19:00 | LinearRegression |
| `TA_Model_XGB.py` | same windowing as above | same target | XGBRegressor |
| `TA_Model_XGB_Mult.py` | same windowing, pooled across MSFT + AAPL with one-hot ticker | same target | XGBRegressor |

Missing minutes are forward- and back-filled across each row before windowing. Time-of-day filters follow the timezone of the index `yfinance` returns.

## Evaluation

Every script splits its data with `train_test_split(test_size=0.2, random_state=0)`, fits, and reports mean squared error on the held-out portion. Models are not saved between runs — each execution downloads fresh data, fits, prints, and exits.

These are exploratory research scripts, not a trading system, and nothing here is investment advice.
