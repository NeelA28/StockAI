import numpy as np
import pandas as pd
import pytest

from stockai import cli, data, features, model


def test_next_bar_pairs_each_bar_with_the_following_one(hourly):
    ds = features.next_bar_dataset(hourly, target="High")
    # 7 bars a day -> 6 pairs a day; the last bar of a day has no target
    assert len(ds.X) == 2 * 6 * 6
    aaa = hourly[hourly["ticker"] == "AAA"]
    first = ds.meta[ds.meta["ticker"] == "AAA"].iloc[0]
    assert first["ref_price"] == aaa["Close"].iloc[0]
    assert first["target_price"] == aaa["High"].iloc[1]
    assert ds.meta["time"].dt.time.max() < pd.Timestamp("15:30").time()


def test_next_bar_survives_missing_bars(hourly):
    aaa = hourly[hourly["ticker"] == "AAA"]
    holed = aaa.drop(aaa.index[3])
    ds = features.next_bar_dataset(holed, target="Close")
    expected = holed["Close"].groupby(holed.index.normalize()).shift(-1).dropna()
    assert ds.meta["target_price"].tolist() == expected.tolist()


def test_one_hot_adds_a_column_per_ticker(hourly):
    ds = features.next_bar_dataset(hourly, one_hot=True)
    assert {"ticker_AAA", "ticker_BBB"} <= set(ds.X.columns)
    assert all(np.issubdtype(t, np.number) for t in ds.X.dtypes)


def test_window_target_comes_strictly_after_features(minutely):
    ds = features.window_dataset(minutely, window=60, horizon=60)
    assert len(ds.X) == 6 * 5
    row = ds.meta.iloc[0]
    day = minutely[minutely.index.normalize() == row["time"].normalize()]
    assert row["time"].strftime("%H:%M") == "10:30"
    assert row["ref_price"] == day["Close"].iloc[59]
    assert row["target_price"] == day["High"].iloc[60:120].max()


def test_window_skips_incomplete_sessions(minutely):
    first_day = minutely.index.normalize()[0]
    half_day = minutely[(minutely.index.normalize() != first_day) | (minutely.index.hour < 12)]
    assert len(features.window_dataset(half_day).X) == 5 * 5


def test_range_target_and_baseline_use_the_right_bars(long_hourly):
    aaa = long_hourly[long_hourly["ticker"] == "AAA"]
    ds = features.range_dataset(aaa, lookback_days=20)
    rng = (aaa["High"] - aaa["Low"]) / aaa["Close"] * 100
    i = len(ds.meta) - 1  # last sample: features from the 14:30 bar of the last day
    t = ds.meta["time"][i]
    assert t.strftime("%H:%M") == "14:30"
    nxt = t + pd.Timedelta(hours=1)
    assert ds.y[i] == pytest.approx(rng[nxt])
    same_hour_before = rng[(rng.index.time == nxt.time()) & (rng.index < nxt)]
    assert ds.meta["baseline"][i] == pytest.approx(same_hour_before.tail(20).mean())
    assert not ds.X.isna().any().any()


def test_split_is_chronological(hourly):
    ds = features.next_bar_dataset(hourly)
    train, test = model.chronological_split(ds, 0.25)
    assert train.sum() and test.sum()
    assert ds.meta["time"][train].max() < ds.meta["time"][test].min()


@pytest.mark.parametrize("kind", ["linear", "xgb"])
def test_cli_run_end_to_end(hourly, long_hourly, minutely, kind):
    parser = cli.build_parser()
    for argv, bars in (
        (["next-bar", "--tickers", "AAA", "BBB", "--model", kind], hourly),
        (["range", "--tickers", "AAA", "BBB", "--model", kind], long_hourly),
        (["window", "--tickers", "AAA", "--model", kind], minutely),
    ):
        _, metrics, preds = cli.run(parser.parse_args(argv), bars)
        assert len(preds) == metrics["test_rows"]
        assert metrics["test_rows"] > 0
        assert np.isfinite(metrics["rmse"]) and np.isfinite(metrics["naive_rmse"])


def test_tidy_flattens_yfinance_output():
    idx = pd.date_range("2025-03-03 13:30", periods=9, freq="1h", tz="UTC")
    cols = pd.MultiIndex.from_product([["Close", "High", "Low", "Open", "Volume"], ["AAPL"]])
    raw = pd.DataFrame(np.arange(45.0).reshape(9, 5), index=idx, columns=cols)
    out = data.tidy(raw, "AAPL")
    assert list(out.columns) == ["ticker"] + data.COLUMNS
    assert str(out.index.tz) == "America/New_York"
    assert out.index[0].strftime("%H:%M") == "09:30"  # 08:30 ET bar dropped
    assert out.index[-1].strftime("%H:%M") == "15:30"
