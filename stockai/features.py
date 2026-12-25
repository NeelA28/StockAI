"""Turn tidy OHLCV bars into supervised-learning datasets.

Both builders work in *relative* terms: features and targets are expressed as
a fractional change from a reference price known at prediction time. That
keeps tickers with different price levels comparable and lets tree models
generalise to price levels they have not seen. ``meta`` carries what is needed
to turn predictions back into prices.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

SESSION_MINUTES = 390  # 09:30-16:00


@dataclass
class Dataset:
    X: pd.DataFrame
    y: pd.Series
    meta: pd.DataFrame  # time, ticker, plus what evaluation needs (see below)
    # "price": y is target_price / ref_price - 1; meta has ref_price, target_price
    # "direction": y is 1 if the next bar closes higher, else 0
    kind: str = "price"


def next_bar_dataset(data, target="High", one_hot=False):
    """One row per bar; predict ``target`` of the next bar in the same session."""
    parts = []
    for ticker, g in data.groupby("ticker"):
        g = g.sort_index().dropna()
        day = g.index.normalize()
        close = g["Close"]
        X = pd.DataFrame(
            {
                "open_rel": g["Open"] / close - 1,
                "high_rel": g["High"] / close - 1,
                "low_rel": g["Low"] / close - 1,
                "prev_return": close.groupby(day).pct_change().fillna(0.0),
                "volume_rel": g["Volume"] / g["Volume"].expanding().mean(),
                "bar_of_day": g.groupby(day).cumcount(),
            }
        )
        # shift within the day so the last bar never pairs with tomorrow's open
        target_price = g[target].groupby(day).shift(-1)
        X["ticker"] = ticker
        X["ref_price"] = close
        X["target_price"] = target_price
        parts.append(X[target_price.notna()])
    return _finish(parts, one_hot)


def window_dataset(data, window=60, horizon=60, one_hot=False):
    """Intraday shape model on 1-minute bars.

    Features are the ``window`` one-minute Opens before a cutoff; the target
    is the highest High in the ``horizon`` minutes after it. Cutoffs step
    through the session every ``horizon`` minutes.
    """
    rows = []
    for ticker, g in data.groupby("ticker"):
        for day, d in g.groupby(g.index.normalize()):
            grid = pd.date_range(
                day + pd.Timedelta(hours=9, minutes=30), periods=SESSION_MINUTES, freq="1min"
            )
            d = d[~d.index.duplicated()].reindex(grid)
            if d["Open"].notna().mean() < 0.8:  # half days, outages
                continue
            opens = d["Open"].ffill().bfill().to_numpy()
            closes = d["Close"].ffill().bfill().to_numpy()
            highs = d["High"].to_numpy()
            for i, start in enumerate(range(0, SESSION_MINUTES - window - horizon + 1, horizon)):
                cut = start + window
                future = highs[cut : cut + horizon]
                if np.isnan(future).all():
                    continue
                ref = closes[cut - 1]
                row = dict(zip(range(window), opens[start:cut] / ref - 1))
                row.update(
                    slot=i,
                    ticker=ticker,
                    ref_price=ref,
                    target_price=np.nanmax(future),
                    time=grid[cut],
                )
                rows.append(row)
    if not rows:
        raise ValueError("no complete sessions to build windows from")
    frame = pd.DataFrame(rows).set_index("time")
    frame.columns = frame.columns.astype(str)
    return _finish([frame], one_hot)


def direction_dataset(data, one_hot=False, lookback_days=20):
    """Hourly bars; predict whether the next bar closes above this one.

    Every feature describes the bar that just closed or the path up to it;
    the label looks one bar ahead within the same session.
    """
    parts = []
    for ticker, g in data.groupby("ticker"):
        g = g.sort_index().dropna()
        day = g.index.normalize()
        o, h, l, c, v = (g[k] for k in ["Open", "High", "Low", "Close", "Volume"])
        slot = pd.Series(((g.index.hour - 9) * 60 + g.index.minute - 30) // 60, index=g.index)
        span = (h - l).replace(0, np.nan)
        ret = c.pct_change() * 100  # close-to-close, in percent
        rng = (h - l) / c * 100

        def usual(series):  # typical value for this hour, from earlier days only
            return series.groupby(slot).transform(
                lambda x: x.shift(1).rolling(lookback_days, min_periods=5).mean()
            )

        day_open = o.groupby(day).transform("first")
        day_high = h.groupby(day).cummax()
        day_low = l.groupby(day).cummin()
        day_span = (day_high - day_low).replace(0, np.nan)
        prev_day_close = c.groupby(day).last().shift(1).reindex(day).to_numpy()

        X = pd.DataFrame(
            {
                # the bar itself
                "bar_return": (c / o - 1) * 100,
                "open_vs_close": (o / c - 1) * 100,
                "high_vs_close": (h / c - 1) * 100,
                "low_vs_close": (l / c - 1) * 100,
                "range": rng,
                "close_in_range": (c - l) / span,
                "upper_wick": (h - np.maximum(o, c)) / span,
                "lower_wick": (np.minimum(o, c) - l) / span,
                "body_share": (c - o).abs() / span,
                "volume_vs_usual": v / usual(v),
                "range_vs_usual": rng / usual(rng),
                # recent path
                "return": ret,
                "return_lag1": ret.shift(1),
                "return_lag2": ret.shift(2),
                "return_day": c.pct_change(7) * 100,
                "return_week": c.pct_change(35) * 100,
                "vs_avg_day": (c / c.rolling(7).mean() - 1) * 100,
                "vs_avg_week": (c / c.rolling(35).mean() - 1) * 100,
                "volatility_day": ret.rolling(7).std(),
                "up_bars_day": (ret > 0).rolling(7).mean(),
                # today so far
                "return_today": (c / day_open - 1) * 100,
                "overnight_gap": (day_open / prev_day_close - 1) * 100,
                "pos_in_day_range": (c - day_low) / day_span,
                # calendar
                "hour_slot": slot,
                "weekday": g.index.dayofweek,
            }
        )
        next_close = c.groupby(day).shift(-1)
        X["ticker"] = ticker
        X["target"] = (next_close > c).astype(float).where(next_close.notna())
        parts.append(X.dropna())

    frame = pd.concat(parts).sort_index(kind="stable")
    meta = frame[["ticker"]].reset_index(names="time")
    y = frame["target"].astype(int).reset_index(drop=True).rename("next_bar_up")
    X = frame.drop(columns=["ticker", "target"]).reset_index(drop=True)
    if one_hot:
        X = pd.concat([X, pd.get_dummies(meta["ticker"], prefix="ticker", dtype=float)], axis=1)
    return Dataset(X, y, meta, kind="direction")


def _finish(parts, one_hot):
    frame = pd.concat(parts).sort_index(kind="stable")
    meta = frame[["ticker", "ref_price", "target_price"]].reset_index(names="time")
    X = frame.drop(columns=["ticker", "ref_price", "target_price"]).reset_index(drop=True)
    if one_hot:
        dummies = pd.get_dummies(meta["ticker"], prefix="ticker", dtype=float)
        X = pd.concat([X, dummies], axis=1)
    y = (meta["target_price"] / meta["ref_price"] - 1).rename("target_return")
    return Dataset(X, y, meta)
