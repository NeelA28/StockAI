"""Turn bars into a yes/no prediction problem for one lookback and horizon.

Inputs describe what the stock and the market did over the last ``lookback``
bars. The answers look ``horizon`` bars ahead:

* ``up``   - the stock's close is higher ``horizon`` bars from now
* ``beat`` - the stock's return over those bars is above the market's

Everything is a percentage or a ratio, never a raw price, so stocks at
different price levels can be pooled.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

TARGETS = ["up", "beat"]


@dataclass
class Dataset:
    X: pd.DataFrame
    y: pd.DataFrame  # one 0/1 column per target
    time: pd.Series  # when each prediction is made
    ticker: pd.Series


def build_dataset(bars, market, lookback, horizon, same_session=False):
    """One row per stock per sampled bar.

    ``bars`` holds the stocks, ``market`` the market's bars on the same clock.
    Rows are sampled every ``horizon`` bars so that no two answers for the
    same stock overlap. With ``same_session`` (intraday bars) an answer must
    land on the same day as its inputs.
    """
    market_close = market["Close"]
    market_close = market_close[~market_close.index.duplicated()].sort_index()
    sample_times = market_close.index[::horizon]

    parts = []
    for ticker, g in bars.groupby("ticker"):
        g = g[~g.index.duplicated()].sort_index()
        m = market_close.reindex(g.index).ffill()
        frame = _inputs(g, m, lookback)

        close = g["Close"]
        stock_fwd = close.shift(-horizon) / close - 1
        market_fwd = m.shift(-horizon) / m - 1
        if same_session:
            day = pd.Series(g.index.normalize(), index=g.index)
            stock_fwd = stock_fwd.where(day.shift(-horizon) == day)
        known = stock_fwd.notna() & market_fwd.notna()
        frame["up"] = (stock_fwd > 0).astype(float).where(known)
        frame["beat"] = (stock_fwd > market_fwd).astype(float).where(known)
        frame["ticker"] = ticker

        frame = frame[frame.index.isin(sample_times)]
        parts.append(frame.replace([np.inf, -np.inf], np.nan).dropna())

    full = pd.concat(parts).sort_index(kind="stable")
    time = full.index.to_series().reset_index(drop=True).rename("time")
    full = full.reset_index(drop=True)
    return Dataset(
        X=full.drop(columns=TARGETS + ["ticker"]),
        y=full[TARGETS].astype(int),
        time=time,
        ticker=full["ticker"],
    )


def _inputs(g, m, lookback):
    """Inputs known at each bar's close, using at most ``lookback`` bars of history."""
    o, h, l, c, v = (g[k] for k in ["Open", "High", "Low", "Close", "Volume"])
    span = (h - l).replace(0, np.nan)
    v = v.replace(0, np.nan)  # a bar with no trades has no volume ratio
    ret = c.pct_change() * 100
    mret = m.pct_change() * 100

    f = {  # the bar that just closed
        "last_return": ret,
        "last_open_to_close": (c / o - 1) * 100,
        "last_range": (h - l) / c * 100,
        "last_close_in_range": (c - l) / span,
        "last_volume_change": np.log(v / v.shift(1)),
        "last_market_return": mret,
        "last_return_vs_market": ret - mret,
    }
    if lookback > 1:  # the path over the whole lookback window
        n, half = lookback, lookback // 2
        hi, lo = c.rolling(n).max(), c.rolling(n).min()
        window_return = (c / c.shift(n) - 1) * 100
        market_return = (m / m.shift(n) - 1) * 100
        f.update(
            {
                "return": window_return,
                "return_first_half": (c.shift(half) / c.shift(n) - 1) * 100,
                "return_second_half": (c / c.shift(half) - 1) * 100,
                "volatility": ret.rolling(n).std(),
                "up_share": (ret > 0).astype(float).rolling(n).mean().where(ret.shift(n - 1).notna()),
                "position_in_range": (c - lo) / (hi - lo).replace(0, np.nan),
                "below_high": (c / hi - 1) * 100,
                "volume_trend": np.log(v.rolling(half).mean() / v.rolling(n).mean()),
                "market_return": market_return,
                "market_volatility": mret.rolling(n).std(),
                "return_vs_market": window_return - market_return,
            }
        )
    return pd.DataFrame(f)
