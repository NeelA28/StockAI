"""Model construction, time-ordered splitting and evaluation."""
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def make_model(kind="xgb", classify=False):
    """A regressor, or with ``classify`` a classifier, of the requested kind."""
    if kind == "linear":
        if classify:
            return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        return LinearRegression()
    if kind == "xgb":
        from xgboost import XGBClassifier, XGBRegressor

        return (XGBClassifier if classify else XGBRegressor)(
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

    Returns ``(model, metrics)``. For price datasets, errors are in price
    units next to a naive baseline that predicts "no change from the
    reference price". For direction datasets, see ``_direction_metrics``.
    """
    train, test = chronological_split(dataset, test_size)
    model = make_model(kind, classify=dataset.kind == "direction")
    model.fit(dataset.X[train], dataset.y[train])
    if dataset.kind == "direction":
        return model, _direction_metrics(model, dataset, train, test)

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


def _direction_metrics(model, dataset, train, test):
    """Accuracy next to always guessing whichever direction was commoner in training."""
    actual = dataset.y[test]
    prob_up = model.predict_proba(dataset.X[test])[:, 1]
    majority = int(dataset.y[train].mean() >= 0.5)
    return {
        "train_rows": int(train.sum()),
        "test_rows": int(test.sum()),
        "accuracy": accuracy_score(actual, prob_up >= 0.5),
        "naive_accuracy": float((actual == majority).mean()),
        "auc": roc_auc_score(actual, prob_up),
        "up_share": float(actual.mean()),
    }
