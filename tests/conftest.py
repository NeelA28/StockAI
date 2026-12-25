import numpy as np
import pandas as pd
import pytest


def make_bars(ticker, freq, days=6, base=100.0, seed=0):
    rng = np.random.default_rng(seed)
    periods = 7 if freq == "1h" else 390
    frames = []
    for day in pd.bdate_range("2025-03-03", periods=days, tz="America/New_York"):
        idx = pd.date_range(day + pd.Timedelta(hours=9, minutes=30), periods=periods, freq=freq)
        close = base * (1 + rng.normal(0, 0.001, periods).cumsum())
        open_ = close * (1 + rng.normal(0, 0.0005, periods))
        frames.append(
            pd.DataFrame(
                {
                    "ticker": ticker,
                    "Open": open_,
                    "High": np.maximum(open_, close) * 1.001,
                    "Low": np.minimum(open_, close) * 0.999,
                    "Close": close,
                    "Volume": rng.integers(1_000, 5_000, periods).astype(float),
                },
                index=idx,
            )
        )
    return pd.concat(frames)


@pytest.fixture
def hourly():
    return pd.concat([make_bars("AAA", "1h"), make_bars("BBB", "1h", base=400, seed=1)]).sort_index(kind="stable")


@pytest.fixture
def minutely():
    return make_bars("AAA", "1min")


@pytest.fixture
def long_hourly():
    return pd.concat(
        [make_bars("AAA", "1h", days=40), make_bars("BBB", "1h", days=40, base=400, seed=1)]
    ).sort_index(kind="stable")
