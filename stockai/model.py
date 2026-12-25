"""Model construction, time-ordered splitting and evaluation."""
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error


def make_model(kind="xgb"):
    if kind == "linear":
        return LinearRegression()
    if kind == "xgb":
        from xgboost import XGBRegressor

        return XGBRegressor(
            n_estimators=500,
            learning_rate=0.03,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=1,
            reg_lambda=1,
            min_child_weight=3,
            random_state=42,
        )
    raise ValueError(f"unknown model kind: {kind!r}")


def chronological_split(dataset, test_size=0.2):
    """Boolean train/test masks: the most recent ``test_size`` of time is the test set.

    A shuffled split would let the model train on bars that come after the
    ones it is tested on, which makes any time-series score meaningless.
    """
    times = np.sort(dataset.meta["time"].unique())
    if len(times) < 2:
        raise ValueError("need at least two timestamps to split")
    cutoff = times[min(len(times) - 1, max(1, int(len(times) * (1 - test_size))))]
    test = (dataset.meta["time"] >= cutoff).to_numpy()
    return ~test, test


def train_and_evaluate(dataset, kind="xgb", test_size=0.2):
    """Fit on the early part of the data and score on the rest.

    Returns ``(model, metrics)``. Errors are in price units, next to a naive
    baseline that predicts "no change from the reference price".
    """
    train, test = chronological_split(dataset, test_size)
    model = make_model(kind)
    model.fit(dataset.X[train], dataset.y[train])

    meta = dataset.meta[test]
    actual = meta["target_price"]
    predicted = meta["ref_price"] * (1 + model.predict(dataset.X[test]))
    naive = meta["ref_price"]
    metrics = {
        "train_rows": int(train.sum()),
        "test_rows": int(test.sum()),
        "mae": mean_absolute_error(actual, predicted),
        "rmse": mean_squared_error(actual, predicted) ** 0.5,
        "naive_mae": mean_absolute_error(actual, naive),
        "naive_rmse": mean_squared_error(actual, naive) ** 0.5,
    }
    return model, metrics
