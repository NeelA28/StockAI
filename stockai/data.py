"""Download OHLCV bars from Yahoo Finance into one tidy frame."""
from datetime import date, timedelta

import pandas as pd

MARKET_TZ = "America/New_York"
COLUMNS = ["Open", "High", "Low", "Close", "Volume"]

# Yahoo limits how much intraday history it serves, and how much per request.
MAX_DAYS_BACK = {"1m": 29, "1h": 729}
CHUNK_DAYS = {"1m": 7}


def download(tickers, interval="1h", days_back=None):
    """Return regular-session bars for ``tickers``.

    The result is indexed by timestamp (US/Eastern) with a ``ticker`` column
    followed by Open/High/Low/Close/Volume, sorted by time.
    """
    import yfinance as yf  # imported here so the rest of the package works offline

    if days_back is None:
        days_back = MAX_DAYS_BACK.get(interval, 729)
    chunk = timedelta(days=CHUNK_DAYS.get(interval, days_back))
    end = date.today() + timedelta(days=1)
    start = end - timedelta(days=days_back)

    frames = []
    for ticker in tickers:
        chunk_start = start
        while chunk_start < end:
            chunk_end = min(chunk_start + chunk, end)
            raw = yf.download(
                ticker,
                interval=interval,
                start=chunk_start.isoformat(),
                end=chunk_end.isoformat(),
                auto_adjust=True,
                progress=False,
            )
            if raw is not None and not raw.empty:
                frames.append(tidy(raw, ticker))
            chunk_start = chunk_end

    if not frames:
        raise RuntimeError(f"Yahoo Finance returned no data for {list(tickers)}")
    data = pd.concat(frames)
    data = data[~data.set_index("ticker", append=True).index.duplicated()]
    return data.sort_index(kind="stable")


def tidy(raw, ticker):
    """Normalise one yfinance result: flat columns, Eastern time, regular hours."""
    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[COLUMNS]
    if df.index.tz is None:
        df.index = df.index.tz_localize(MARKET_TZ)
    else:
        df.index = df.index.tz_convert(MARKET_TZ)
    df.index.name = "Datetime"
    df = df.between_time("09:30", "15:59")
    df.insert(0, "ticker", ticker)
    return df
