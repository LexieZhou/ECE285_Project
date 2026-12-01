"""Stage 4 evaluation: MI target selection, DOMIAS, TSTR, TVAE batching, summary script."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tabstruct.baselines.tvae import TVAEGenerator
from tabstruct.eval.fidelity import tstr
from tabstruct.eval.privacy import domias_scores, select_membership_targets, vulnerability_scores

ROOT = Path(__file__).resolve().parents[1]


def _iid_table(n: int, seed: int, d: int = 8, card: int = 4) -> pd.DataFrame:
    """Skewed independent categorical columns, so some rows are much rarer than others."""
    rng = np.random.default_rng(seed)
    p = np.array([0.7, 0.2, 0.07, 0.03])[:card]
    p = p / p.sum()
    return pd.DataFrame(rng.choice(card, size=(n, d), p=p), columns=[f"c{j}" for j in range(d)])


def test_outlier_targets_match_under_null():
    """Members and non-members from one distribution must give matched outlier sets.

    With a train pool of 200 and a test pool of 5000, the old selection took the
    top-100 non-members from all 5000 test rows: far more isolated than the top-100 of
    200 members, so even a generator that never saw `train` could separate them.
    """
    gaps = []
    for seed in range(5):
        train, test = _iid_table(200, seed), _iid_table(5000, 1000 + seed)
        targets, labels = select_membership_targets(train, test, count=100, seed=seed)
        outlier = targets["outlier"]
        members, nonmembers = outlier[labels], outlier[~labels]
        # Score both groups against the same independent table: a common yardstick.
        yardstick = _iid_table(2000, 5000 + seed)
        gap = (vulnerability_scores(yardstick, targets=nonmembers).mean()
               - vulnerability_scores(yardstick, targets=members).mean())
        gaps.append(gap)

        # The pre-fix rule (top of the full test set) is clearly more extreme.
        old = np.argsort(-vulnerability_scores(train, targets=test), kind="stable")[:100]
        old_gap = (vulnerability_scores(yardstick, targets=test.iloc[old]).mean()
                   - vulnerability_scores(yardstick, targets=members).mean())
        assert old_gap > 0.02
    assert abs(np.mean(gaps)) < 0.01


def test_membership_targets_shape_and_provenance():
    train, test = _iid_table(150, 0), _iid_table(400, 1)
    targets, labels = select_membership_targets(train, test, count=50, seed=3)
    assert labels.sum() == 50 and (~labels).sum() == 50
    train_rows = set(map(tuple, train.to_numpy()))
    for frame in targets.values():
        assert len(frame) == 100 and list(frame.columns) == list(train.columns)
        assert all(tuple(row) in train_rows for row in frame[labels].to_numpy())
    again, _ = select_membership_targets(train, test, count=50, seed=3)
    for mode in targets:
        pd.testing.assert_frame_equal(targets[mode], again[mode])


def test_domias_uses_schema_cardinalities():
    synth, reference = _iid_table(300, 0, d=4, card=3), _iid_table(600, 1, d=4, card=3)
    targets = _iid_table(20, 2, d=4, card=3)
    base = domias_scores(targets, synth, reference, cardinalities=[3] * 4)
    # Unobserved category 3 changes the BDeu pseudo-counts: the schema value must be used.
    wider = domias_scores(targets, synth, reference, cardinalities=[4] * 4)
    assert np.isfinite(base).all() and not np.allclose(base, wider)
    with pytest.raises(ValueError, match="cardinality"):
        domias_scores(targets, synth, reference, cardinalities=[2] * 4)
    with pytest.raises(ValueError, match="one entry per column"):
        domias_scores(targets, synth, reference, cardinalities=[3] * 3)


def _labelled(n: int, seed: int, n_classes: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, n_classes, n)
    a = (y + rng.integers(0, 2, n)) % n_classes
    b = rng.integers(0, 3, n)
    return pd.DataFrame({"a": a, "b": b, "y": y})


@pytest.mark.parametrize("synth_classes", [1, 2, 3, 4])
def test_tstr_auc_defined_whatever_classes_synth_contains(synth_classes):
    test = _labelled(2000, 0)
    synth = _labelled(500, 1)
    synth["y"] = synth["y"] % synth_classes
    result = tstr(synth, test, "y", n_classes=4)
    assert result["tstr_n_classes"] == 4
    assert result["tstr_n_synth_classes"] == synth_classes
    assert result["tstr_auc"] is not None and 0.0 <= result["tstr_auc"] <= 1.0
    if synth_classes == 1:
        assert result["tstr_auc"] == pytest.approx(0.5)


def test_tstr_multiclass_matches_sklearn_when_all_classes_present():
    from sklearn.metrics import roc_auc_score

    test, synth = _labelled(2000, 0), _labelled(800, 1)
    ours = tstr(synth, test, "y", n_classes=4)["tstr_auc"]
    # Weighted one-vs-rest AUC, recomputed with sklearn's multiclass implementation.
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.preprocessing import OneHotEncoder

    enc = OneHotEncoder(categories=[np.sort(synth[c].unique()) for c in ["a", "b"]],
                        handle_unknown="ignore", sparse_output=False)
    clf = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_leaf_nodes=31,
                                         l2_regularization=1.0, random_state=0)
    clf.fit(enc.fit_transform(synth[["a", "b"]]), synth["y"])
    proba = clf.predict_proba(enc.transform(test[["a", "b"]]))
    expected = roc_auc_score(test["y"], proba, multi_class="ovr", average="weighted")
    assert ours == pytest.approx(expected)


def test_tstr_binary_uses_class_one():
    test, synth = _labelled(1000, 0, n_classes=2), _labelled(400, 1, n_classes=2)
    result = tstr(synth, test, "y", n_classes=2)
    assert result["tstr_auc"] > 0.5
    with pytest.raises(ValueError, match="target codes"):
        tstr(synth.assign(y=synth["y"] + 5), test, "y", n_classes=2)


def test_tvae_batch_size_scales_with_n():
    assert TVAEGenerator.effective_batch_size(500) == 50
    assert TVAEGenerator.effective_batch_size(5000) == 500
    assert TVAEGenerator.effective_batch_size(20000) == 500
    assert TVAEGenerator.effective_batch_size(7, batch_size=500, min_steps_per_epoch=10) == 1
    for n in (500, 1000, 5000):
        steps_per_epoch = -(-n // TVAEGenerator.effective_batch_size(n))
        assert steps_per_epoch == 10


def test_summarize_stage4_reads_results_layout(tmp_path):
    root = tmp_path / "stage4"
    rng = np.random.default_rng(0)
    for seed in range(3):
        out = root / "child" / "n500" / "smote" / f"seed{seed}"
        out.mkdir(parents=True)
        (out / "metrics.json").write_text(json.dumps(
            {"tvd_test": {"tvd_mean": 0.1 + seed / 100}, "domias_random": {"auc": 0.5}}
        ))
        labels = [True] * 10 + [False] * 10
        (out / "domias_scores.json").write_text(json.dumps({
            mode: {"scores": rng.normal(size=20).tolist(), "is_member": labels}
            for mode in ("random", "outlier")
        }))
    csv = tmp_path / "summary.csv"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/summarize_stage4.py"), "--results", str(root),
         "--out", str(csv), "--bootstrap", "20"],
        check=True, capture_output=True, text=True,
    )
    summary = pd.read_csv(csv)
    assert len(summary) == 1
    row = summary.iloc[0]
    assert (row["dataset"], row["n"], row["variant"], row["n_seeds"]) == ("child", 500, "smote", 3)
    assert row["tvd_mean"] == pytest.approx(0.11)
    assert row["domias_random_n_seeds"] == 3


def test_run_stage4_uses_shared_target_selection():
    spec = importlib.util.spec_from_file_location("run_stage4", ROOT / "scripts/run_stage4.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.select_membership_targets is select_membership_targets
    settings = module._baseline_settings("tvae", 500, {"baselines": {"tvae": {"epochs": 300}}})
    assert settings["batch_size_used"] == 50
