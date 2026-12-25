"""Turn tidy OHLCV bars into supervised-learning datasets.

All builders work in *relative* terms (fractions or percentages of a price
known at prediction time), never raw price levels. That keeps tickers with
different price levels comparable and lets tree models generalise to price
levels they have not seen. ``meta`` carries what evaluation needs.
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
    # "range": y is the next bar's range in percent; meta has baseline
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


def range_dataset(data, one_hot=False, lookback_days=20):
    """Hourly bars; predict the size of the next bar's move.

    The target is the next bar's (High - Low) / Close in percent, within the
    same session. ``meta.baseline`` is the average range of that same hour of
    the day over the previous ``lookback_days`` sessions.
    """
    parts = []
    for ticker, g in data.groupby("ticker"):
        g = g.sort_index().dropna()
        day = g.index.normalize()
        minutes = (g.index.hour - 9) * 60 + g.index.minute - 30
        slot = pd.Series(minutes // 60, index=g.index)
        rng = (g["High"] - g["Low"]) / g["Close"] * 100

        def usual(series):  # typical value for this hour, from earlier days only
            return series.groupby(slot).transform(
                lambda s: s.shift(1).rolling(lookback_days, min_periods=5).mean()
            )

        usual_range = usual(rng)
        prev_close = g["Close"].groupby(day).last().shift(1)
        first_open = g["Open"].groupby(day).first()
        gap = ((first_open / prev_close - 1).abs() * 100).reindex(day).to_numpy()

        X = pd.DataFrame(
            {
                "range": rng,
                "range_lag1": rng.shift(1),
                "range_lag2": rng.shift(2),
                "range_mean_day": rng.rolling(7).mean(),
                "range_mean_week": rng.rolling(35).mean(),
                "range_vs_usual": rng / usual_range,
                "abs_return": (g["Close"] / g["Open"] - 1).abs() * 100,
                "volume_vs_usual": g["Volume"] / usual(g["Volume"]),
                "overnight_gap": gap,
                "hour_slot": slot,
            }
        )
        X["usual_next_range"] = usual_range.groupby(day).shift(-1)
        X["ticker"] = ticker
        X["baseline"] = X["usual_next_range"]
        X["target"] = rng.groupby(day).shift(-1)
        parts.append(X.dropna())

    frame = pd.concat(parts).sort_index(kind="stable")
    meta = frame[["ticker", "baseline"]].reset_index(names="time")
    y = frame["target"].reset_index(drop=True).rename("next_range_pct")
    X = frame.drop(columns=["ticker", "baseline", "target"]).reset_index(drop=True)
    return Dataset(_one_hot(X, meta, one_hot), y, meta, kind="range")


def _one_hot(X, meta, one_hot):
    if not one_hot:
        return X
    dummies = pd.get_dummies(meta["ticker"], prefix="ticker", dtype=float)
    return pd.concat([X, dummies], axis=1)


def _finish(parts, one_hot):
    frame = pd.concat(parts).sort_index(kind="stable")
    meta = frame[["ticker", "ref_price", "target_price"]].reset_index(names="time")
    X = frame.drop(columns=["ticker", "ref_price", "target_price"]).reset_index(drop=True)
    y = (meta["target_price"] / meta["ref_price"] - 1).rename("target_return")
    return Dataset(_one_hot(X, meta, one_hot), y, meta)
