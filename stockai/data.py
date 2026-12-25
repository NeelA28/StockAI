"""Download OHLCV bars from Yahoo Finance and keep a copy on disk."""
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

MARKET_TZ = "America/New_York"
COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
DAILY_START = "2000-01-01"
HOURLY_DAYS = 729  # Yahoo serves about two years of hourly bars


def load(interval, tickers, cache_dir="data", refresh=False):
    """Bars for ``tickers`` at ``interval`` ("1d" or "1h"), downloaded once.

    Returns a frame indexed by timestamp with a ``ticker`` column followed by
    Open/High/Low/Close/Volume (split- and, for daily bars, dividend-adjusted),
    sorted by time. Delete the cache file or pass ``refresh`` to re-download.
    """
    path = Path(cache_dir) / f"{interval}.csv.gz"
    if path.exists() and not refresh:
        bars = _read(path, interval)
        if set(tickers) <= set(bars["ticker"]):
            return bars[bars["ticker"].isin(tickers)]
    bars = download(tickers, interval)
    path.parent.mkdir(parents=True, exist_ok=True)
    bars.to_csv(path)
    return bars


def download(tickers, interval):
    import yfinance as yf  # imported here so the rest of the package works offline

    tickers = list(tickers)
    if interval == "1d":
        start = DAILY_START
    else:
        start = (date.today() - timedelta(days=HOURLY_DAYS)).isoformat()

    frames = []
    for i in range(0, len(tickers), 25):  # modest batches keep Yahoo happy
        batch = tickers[i : i + 25]
        raw = yf.download(
            batch, interval=interval, start=start, auto_adjust=True,
            group_by="ticker", progress=False, threads=True,
        )
        for ticker in batch:
            if ticker in raw.columns.get_level_values(0):
                one = tidy(raw[ticker], ticker, intraday=interval != "1d")
                if not one.empty:
                    frames.append(one)
    missing = sorted(set(tickers) - {f["ticker"].iloc[0] for f in frames})
    if missing:
        print(f"warning: no {interval} data for {', '.join(missing)}")
    if not frames:
        raise RuntimeError("Yahoo Finance returned no data")
    return pd.concat(frames).sort_index(kind="stable")


def tidy(raw, ticker, intraday):
    """Normalise one ticker's yfinance output."""
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[COLUMNS].dropna()
    if intraday:
        if df.index.tz is None:
            df.index = df.index.tz_localize(MARKET_TZ)
        else:
            df.index = df.index.tz_convert(MARKET_TZ)
        df = df.between_time("09:30", "15:59")  # regular session only
    elif df.index.tz is not None:
        df.index = df.index.tz_localize(None)
    df.index.name = "time"
    df.insert(0, "ticker", ticker)
    return df


def _read(path, interval):
    bars = pd.read_csv(path, index_col="time")
    if interval == "1d":
        bars.index = pd.to_datetime(bars.index)
    else:
        bars.index = pd.to_datetime(bars.index, utc=True).tz_convert(MARKET_TZ)
    return bars
