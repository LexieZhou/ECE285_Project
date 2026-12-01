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
    n_classes: int | None = None,
) -> dict[str, float | int | str | None]:
    """Train a gradient-boosted classifier on synthetic rows, evaluate on real test rows.

    All predictors are one-hot encoded because columns contain category codes rather than
    continuous numeric values. `n_classes` is the target's schema cardinality K (codes
    0..K-1); pass it so the metric definition is fixed per dataset. If omitted it is
    inferred from the codes present in both tables.

    The AUC definition depends only on K, never on which classes the synthetic data
    contains. Predicted probabilities are padded with zeros for classes absent from the
    synthetic target. For K = 2, AUC scores class 1 against class 0. For K > 2, it is the
    one-vs-rest AUC weighted by test-class support; classes absent from the test set have
    zero weight. If the synthetic target has a single class, the classifier is that
    constant prediction (AUC 0.5), so degenerate generators are not dropped from averages.
    """
    if target not in synth or target not in test:
        raise ValueError(f"target {target!r} must be a column in both tables")
    features = [col for col in synth.columns if col != target]
    if not features:
        raise ValueError("TSTR requires at least one predictor column")
    if synth.empty or test.empty:
        raise ValueError("synthetic and test tables must both contain rows")

    x_train, y_train = synth[features], synth[target].to_numpy(dtype=np.int64)
    x_test, y_test = test[features], test[target].to_numpy(dtype=np.int64)
    if n_classes is None:
        n_classes = int(max(y_train.max(), y_test.max())) + 1
    if n_classes < 2:
        raise ValueError("TSTR requires a target with at least two classes")
    for name, y in (("synthetic", y_train), ("test", y_test)):
        if y.min() < 0 or y.max() >= n_classes:
            raise ValueError(f"{name} target codes must lie in 0..{n_classes - 1}")

    classes = np.unique(y_train)
    if len(classes) < 2:
        probabilities = np.zeros((len(test), n_classes))
        probabilities[:, classes[0]] = 1.0
        pred = np.full(len(test), classes[0])
        status = "synthetic target has one class; constant predictor"
    else:
        # Fit the encoder on synthetic rows only; unseen test categories become all-zero
        # one-hot blocks rather than leaking test feature values into preprocessing.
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
        probabilities = np.zeros((len(test), n_classes))
        probabilities[:, clf.classes_.astype(np.int64)] = clf.predict_proba(test_encoded)
        status = "ok"

    auc: float | None
    present = np.unique(y_test)
    if len(present) < 2:
        auc, status = None, "AUC unavailable: test target has a single class"
    elif n_classes == 2:
        auc = float(roc_auc_score(y_test == 1, probabilities[:, 1]))
    else:
        weights = np.array([(y_test == c).sum() for c in present], dtype=float)
        per_class = [roc_auc_score(y_test == c, probabilities[:, c]) for c in present]
        auc = float(np.average(per_class, weights=weights))
    return {
        "tstr_accuracy": float(accuracy_score(y_test, pred)),
        "tstr_auc": auc,
        "tstr_status": status,
        "tstr_n_train": len(synth),
        "tstr_n_classes": int(n_classes),
        "tstr_n_synth_classes": len(classes),
        "tstr_target": target,
    }
