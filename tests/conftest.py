import numpy as np
import pandas as pd
import pytest


def make_bars(ticker, index, base=100.0, seed=0):
    rng = np.random.default_rng(seed)
    n = len(index)
    close = base * np.exp(rng.normal(0.0003, 0.01, n).cumsum())
    open_ = close * (1 + rng.normal(0, 0.003, n))
    return pd.DataFrame(
        {
            "ticker": ticker,
            "Open": open_,
            "High": np.maximum(open_, close) * (1 + rng.uniform(0, 0.005, n)),
            "Low": np.minimum(open_, close) * (1 - rng.uniform(0, 0.005, n)),
            "Close": close,
            "Volume": rng.integers(1_000, 5_000, n).astype(float),
        },
        index=index.rename("time"),
    )


def make_set(index, tickers=("AAA", "BBB", "CCC", "DDD")):
    bars = pd.concat([make_bars(t, index, 50 * (i + 1), seed=i + 1) for i, t in enumerate(tickers)])
    return bars.sort_index(kind="stable"), make_bars("SPY", index, 400, seed=0)


@pytest.fixture(scope="session")
def daily():
    return make_set(pd.bdate_range("2015-01-01", periods=900))


@pytest.fixture(scope="session")
def hourly():
    days = pd.bdate_range("2025-01-06", periods=120, tz="America/New_York")
    index = pd.DatetimeIndex(
        [d + pd.Timedelta(hours=9, minutes=30) + pd.Timedelta(hours=k) for d in days for k in range(7)]
    )
    return make_set(index)
