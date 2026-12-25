"""Models and walk-forward testing."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODELS = ["logistic", "xgb"]


def make_model(kind):
    if kind == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    if kind == "xgb":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=20,
            tree_method="hist",
            random_state=42,
        )
    raise ValueError(f"unknown model kind: {kind!r}")


def folds(time, n_folds=5, first_train_share=0.5):
    """Yield ``(train, test)`` boolean masks, walking forward through time.

    The first ``first_train_share`` of the timeline is only ever trained on;
    the rest is cut into ``n_folds`` consecutive test periods, each predicted
    by a model trained on everything before it. The last training timestamp
    before each test period is dropped, so no training answer reaches into
    the period being tested.
    """
    time = pd.Series(time).reset_index(drop=True)
    stamps = np.sort(time.unique())
    edges = np.linspace(int(len(stamps) * first_train_share), len(stamps), n_folds + 1).astype(int)
    for a, b in zip(edges[:-1], edges[1:]):
        if a < 2 or b <= a:
            raise ValueError("not enough history to walk forward")
        train = (time < stamps[a - 1]).to_numpy()
        test = ((time >= stamps[a]) & (time <= stamps[b - 1])).to_numpy()
        yield train, test


def walk_forward(X, y, time, kind, n_folds=5):
    """Score ``kind`` against always guessing the commoner answer.

    Accuracy is averaged per timestamp, then across timestamps, because all
    stocks at one timestamp share the same market and are not independent
    examples. ``margin`` is two standard errors of the edge across timestamps.
    """
    time = pd.Series(time).reset_index(drop=True)
    y = pd.Series(y).reset_index(drop=True)
    scored = []
    for train, test in folds(time, n_folds):
        model = make_model(kind).fit(X[train], y[train])
        guess = int(y[train].mean() >= 0.5)
        scored.append(
            pd.DataFrame(
                {
                    "time": time[test].to_numpy(),
                    "model": model.predict(X[test]) == y[test].to_numpy(),
                    "baseline": y[test].to_numpy() == guess,
                }
            )
        )
    rows = pd.concat(scored)
    per_time = rows.groupby("time")[["model", "baseline"]].mean()
    edge = per_time["model"] - per_time["baseline"]
    return {
        "accuracy": per_time["model"].mean(),
        "baseline": per_time["baseline"].mean(),
        "edge": edge.mean(),
        "margin": 2 * edge.std(ddof=1) / np.sqrt(len(edge)),
        "test_periods": len(edge),
        "test_rows": len(rows),
        "test_start": rows["time"].min(),
    }
