import numpy as np
import pandas as pd
import pytest

from stockai import data, evaluate, features, grid


def rows_for(ds, ticker):
    return ds.ticker[ds.ticker == ticker].index


def test_answers_look_exactly_horizon_bars_ahead(daily):
    bars, market = daily
    ds = features.build_dataset(bars, market, lookback=21, horizon=5)
    close = bars[bars["ticker"] == "AAA"]["Close"]
    mclose = market["Close"]
    for i in rows_for(ds, "AAA")[[0, 40, -1]]:
        at = close.index.get_loc(ds.time[i])
        stock = close.iloc[at + 5] / close.iloc[at] - 1
        mkt = mclose.iloc[at + 5] / mclose.iloc[at] - 1
        assert ds.y["up"][i] == int(stock > 0)
        assert ds.y["beat"][i] == int(stock > mkt)


def test_rows_are_sampled_so_answers_do_not_overlap(daily):
    bars, market = daily
    ds = features.build_dataset(bars, market, lookback=5, horizon=21)
    positions = market.index.get_indexer(ds.time[rows_for(ds, "AAA")])
    assert (np.diff(positions) == 21).all()


def test_inputs_cannot_see_the_future(daily):
    bars, market = daily
    ds = features.build_dataset(bars, market, lookback=63, horizon=5)
    i = rows_for(ds, "BBB")[30]
    t = ds.time[i]

    def tamper(frame):
        out = frame.copy()
        out.loc[out.index > t, ["Open", "High", "Low", "Close", "Volume"]] *= 1.7
        return out

    again = features.build_dataset(tamper(bars), tamper(market), lookback=63, horizon=5)
    j = again.time[(again.time == t) & (again.ticker == "BBB")].index[0]
    pd.testing.assert_series_equal(ds.X.loc[i], again.X.loc[j], check_names=False)


def test_one_bar_lookback_uses_only_last_bar_inputs(daily):
    bars, market = daily
    ds = features.build_dataset(bars, market, lookback=1, horizon=1)
    assert all(c.startswith("last_") for c in ds.X.columns)


def test_intraday_answers_stay_inside_the_session(hourly):
    bars, market = hourly
    ds = features.build_dataset(bars, market, lookback=7, horizon=1, same_session=True)
    assert ds.time.dt.strftime("%H:%M").max() == "14:30"


def test_folds_train_strictly_before_test_with_a_gap():
    time = pd.Series(np.repeat(pd.bdate_range("2020-01-01", periods=100), 3))
    seen = []
    for train, test in evaluate.folds(time, n_folds=4):
        stamps = np.sort(time.unique())
        gap = stamps[np.searchsorted(stamps, time[train].max()) + 1]
        assert gap < time[test].min()  # one timestamp is left out in between
        seen.append(time[test])
    tested = pd.concat(seen)
    assert tested.is_unique is False and tested.nunique() == 50  # last half, each stamp once
    assert tested.index.is_unique


@pytest.mark.parametrize("kind", evaluate.MODELS)
def test_walk_forward_finds_a_planted_signal_and_nothing_in_noise(kind):
    rng = np.random.default_rng(0)
    n = 4000
    time = np.repeat(pd.bdate_range("2010-01-01", periods=n // 4), 4)
    X = pd.DataFrame({"signal": rng.normal(size=n), "noise": rng.normal(size=n)})
    planted = (X["signal"] + rng.normal(scale=0.5, size=n) > 0).astype(int)
    random = pd.Series(rng.integers(0, 2, n))

    found = evaluate.walk_forward(X, planted, time, kind)
    assert found["edge"] > 0.2 and found["edge"] > found["margin"]
    nothing = evaluate.walk_forward(X, random, time, kind)
    assert abs(nothing["edge"]) < 0.06


def test_grid_runs_end_to_end(daily, hourly):
    lines = []
    results = grid.run(
        horizons=["1 hour", "1 week"], lookbacks=["1 bar", "1 week"], models=["logistic"],
        bars_by_interval={"1d": daily, "1h": hourly}, log=lines.append,
    )
    assert len(results) == len(lines) == 2 * 2 * 2
    assert results["accuracy"].between(0, 1).all()
    table = grid.edge_table(results, "beat", "logistic")
    assert list(table.index) == ["1 bar", "1 week"] and list(table.columns) == ["1 hour", "1 week"]


def test_tidy_handles_yfinance_shapes():
    idx = pd.date_range("2025-03-03 13:30", periods=9, freq="1h", tz="UTC")
    cols = pd.MultiIndex.from_product([["Close", "High", "Low", "Open", "Volume"], ["AAPL"]])
    raw = pd.DataFrame(np.arange(45.0).reshape(9, 5), index=idx, columns=cols)
    out = data.tidy(raw, "AAPL", intraday=True)
    assert list(out.columns) == ["ticker"] + data.COLUMNS
    assert out.index[0].strftime("%H:%M") == "09:30" and out.index[-1].strftime("%H:%M") == "15:30"

    day = data.tidy(raw.droplevel(1, axis=1).set_axis(idx.tz_localize(None).normalize() + pd.to_timedelta(range(9), "D")), "AAPL", intraday=False)
    assert day.index.tz is None and len(day) == 9


def test_cache_round_trips_both_intervals(tmp_path, daily, hourly):
    for interval, (bars, _) in {"1d": daily, "1h": hourly}.items():
        bars.to_csv(tmp_path / f"{interval}.csv.gz")
        back = data.load(interval, ["AAA", "BBB"], cache_dir=tmp_path)
        expected = bars[bars["ticker"].isin(["AAA", "BBB"])]
        pd.testing.assert_frame_equal(back, expected, check_freq=False)
