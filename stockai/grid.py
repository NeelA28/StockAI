"""The experiment: every lookback against every horizon."""
import pandas as pd

from stockai import data, evaluate, features, universe

BARS_PER_DAY = {"1d": 1, "1h": 7}
# name -> trading days of history the model sees ("1 bar" is a single bar)
LOOKBACKS = {"1 bar": 0, "1 week": 5, "1 month": 21, "3 months": 63, "1 year": 252}
# name -> (bar size, bars ahead)
HORIZONS = {
    "1 hour": ("1h", 1),
    "1 day": ("1d", 1),
    "1 week": ("1d", 5),
    "1 month": ("1d", 21),
    "3 months": ("1d", 63),
}


def run(tickers=universe.TICKERS, horizons=None, lookbacks=None, models=evaluate.MODELS,
        cache_dir="data", refresh=False, bars_by_interval=None, log=print):
    """Run the grid and return one row per (horizon, lookback, target, model).

    ``bars_by_interval`` maps "1d"/"1h" to ``(stock bars, market bars)`` and
    skips downloading; it exists for tests.
    """
    horizons = list(horizons or HORIZONS)
    lookbacks = list(lookbacks or LOOKBACKS)
    loaded = dict(bars_by_interval or {})
    results = []
    for horizon in horizons:
        interval, ahead = HORIZONS[horizon]
        if interval not in loaded:
            everything = data.load(interval, list(tickers) + [universe.MARKET], cache_dir, refresh)
            is_market = everything["ticker"] == universe.MARKET
            loaded[interval] = (everything[~is_market], everything[is_market])
        bars, market = loaded[interval]
        for lookback in lookbacks:
            n_bars = max(1, LOOKBACKS[lookback] * BARS_PER_DAY[interval])
            ds = features.build_dataset(bars, market, n_bars, ahead, same_session=interval != "1d")
            for target in features.TARGETS:
                for kind in models:
                    score = evaluate.walk_forward(ds.X, ds.y[target], ds.time, kind)
                    results.append(
                        {"horizon": horizon, "lookback": lookback, "target": target, "model": kind, **score}
                    )
                    log(
                        f"{horizon:>9} ahead | {lookback:>9} back | {target:4} | {kind:8} | "
                        f"{score['accuracy']:.1%} vs {score['baseline']:.1%} baseline "
                        f"({score['edge'] * 100:+.1f} ±{score['margin'] * 100:.1f})"
                    )
    return pd.DataFrame(results)


def edge_table(results, target, model):
    """Edge over the baseline in percentage points, lookbacks down, horizons across.

    A star marks an edge larger than its margin of error.
    """
    part = results[(results["target"] == target) & (results["model"] == model)]

    def cell(r):
        star = "*" if abs(r["edge"]) > r["margin"] else " "
        return f"{r['edge'] * 100:+.1f} ±{r['margin'] * 100:.1f}{star}"

    table = part.assign(cell=part.apply(cell, axis=1)).pivot(index="lookback", columns="horizon", values="cell")
    rows = [k for k in LOOKBACKS if k in table.index]
    cols = [k for k in HORIZONS if k in table.columns]
    return table.loc[rows, cols]
