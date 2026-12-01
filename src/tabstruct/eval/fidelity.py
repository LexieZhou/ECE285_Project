"""Fidelity of synthetic data: marginal TVD and train-synthetic-test-real (TSTR)."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.preprocessing import OneHotEncoder


def tvd_marginals(real: pd.DataFrame, synth: pd.DataFrame) -> dict[str, float]:
    """Average 1-way and 2-way total variation distance between two coded tables.

    The dataframes must use the same columns and integer codes. Every marginal uses the
    union of observed categories in the two inputs, so a category missing from one side
    contributes its full probability difference rather than disappearing.
    """
    if list(real.columns) != list(synth.columns):
        raise ValueError("real and synthetic data must have identical columns in the same order")
    if real.empty or synth.empty:
        raise ValueError("real and synthetic tables must both contain rows")

    def tvd(cols: tuple[str, ...]) -> float:
        real_counts = real.groupby(list(cols), dropna=False).size()
        synth_counts = synth.groupby(list(cols), dropna=False).size()
        index = real_counts.index.union(synth_counts.index, sort=False)
        p = real_counts.reindex(index, fill_value=0).to_numpy(dtype=float) / len(real)
        q = synth_counts.reindex(index, fill_value=0).to_numpy(dtype=float) / len(synth)
        return float(0.5 * np.abs(p - q).sum())

    columns = list(real.columns)
    one_way = [tvd((col,)) for col in columns]
    two_way = [tvd(pair) for pair in combinations(columns, 2)]
    return {
        "tvd_1way": float(np.mean(one_way)),
        "tvd_2way": float(np.mean(two_way)) if two_way else float("nan"),
        "tvd_mean": float(np.mean(one_way + two_way)),
    }


def tstr(
    synth: pd.DataFrame,
    test: pd.DataFrame,
    target: str,
    seed: int = 0,
) -> dict[str, float | int | str | None]:
    """Train a gradient-boosted classifier on synthetic rows, evaluate on real test rows.

    All predictors are one-hot encoded because columns contain category codes rather than
    continuous numeric values. The highest target code is treated as the positive class
    for binary AUC. For multiclass targets, weighted one-vs-rest AUC is reported.
    """
    if target not in synth or target not in test:
        raise ValueError(f"target {target!r} must be a column in both tables")
    features = [col for col in synth.columns if col != target]
    if not features:
        raise ValueError("TSTR requires at least one predictor column")
    if synth.empty or test.empty:
        raise ValueError("synthetic and test tables must both contain rows")

    x_train, y_train = synth[features], synth[target].to_numpy()
    x_test, y_test = test[features], test[target].to_numpy()
    classes = np.unique(y_train)
    if len(classes) < 2:
        return {"tstr_accuracy": None, "tstr_auc": None,
                "tstr_status": "synthetic target has fewer than two classes",
                "tstr_n_train": len(synth)}

    # Fit the encoder on synthetic training rows only; unseen test categories are handled
    # as all-zero one-hot blocks rather than leaking test feature values into preprocessing.
    categories = [np.sort(x_train[col].unique()) for col in features]
    encoder = OneHotEncoder(categories=categories, handle_unknown="ignore", sparse_output=False)
    train_encoded = encoder.fit_transform(x_train)
    test_encoded = encoder.transform(x_test)
    clf = HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.1, max_leaf_nodes=31,
        l2_regularization=1.0, random_state=seed,
    )
    clf.fit(train_encoded, y_train)
    pred = clf.predict(test_encoded)
    accuracy = float(accuracy_score(y_test, pred))

    auc: float | None
    status = "ok"
    try:
        probabilities = clf.predict_proba(test_encoded)
        if len(clf.classes_) == 2:
            positive = clf.classes_[-1]
            auc = float(roc_auc_score(y_test == positive, probabilities[:, -1]))
        else:
            auc = float(roc_auc_score(
                y_test, probabilities, labels=clf.classes_, multi_class="ovr", average="weighted"
            ))
    except ValueError as exc:
        auc, status = None, f"AUC unavailable: {exc}"
    return {
        "tstr_accuracy": accuracy,
        "tstr_auc": auc,
        "tstr_status": status,
        "tstr_n_train": len(synth),
        "tstr_target": target,
    }
