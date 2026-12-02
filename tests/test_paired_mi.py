import json

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from tabstruct.eval.paired_mi import (
    LOSS_CELLS,
    SeedCells,
    analyze_setting,
    bootstrap_auc_draws,
    load_domias_seed,
    loss_mi_cells,
    pooled_differences,
    weighted_auc,
)


def test_weighted_auc_with_unit_weights_matches_sklearn_including_ties():
    rng = np.random.default_rng(0)
    member = rng.integers(0, 6, 40).astype(float)  # many ties
    nonmember = rng.integers(0, 5, 70).astype(float)
    got = weighted_auc(member, nonmember, np.ones((1, 40)), np.ones((1, 70)))[0]
    labels = np.r_[np.ones(40), np.zeros(70)]
    assert got == pytest.approx(roc_auc_score(labels, np.r_[member, nonmember]))


def test_weighted_auc_equals_auc_of_the_repeated_rows():
    rng = np.random.default_rng(1)
    member, nonmember = rng.normal(size=12), rng.normal(size=9)
    w1, w0 = rng.integers(0, 4, 12), rng.integers(0, 4, 9)
    w1[0], w0[0] = 1, 1  # keep both groups non-empty
    expanded = np.r_[np.repeat(member, w1), np.repeat(nonmember, w0)]
    labels = np.r_[np.ones(w1.sum()), np.zeros(w0.sum())]
    got = weighted_auc(member, nonmember, w1[None], w0[None])[0]
    assert got == pytest.approx(roc_auc_score(labels, expanded))


def test_bootstrap_draws_are_paired_across_variants():
    rng = np.random.default_rng(2)
    member, nonmember = rng.normal(size=50), rng.normal(size=80)
    draws = bootstrap_auc_draws({"a": (member, nonmember), "b": (member, nonmember)},
                                200, np.random.default_rng(3))
    np.testing.assert_array_equal(draws["a"], draws["b"])  # identical scores -> zero diff
    assert np.nanstd(draws["a"]) > 0


def _synthetic_seeds(n_seeds=5, leak=1.0):
    """'leaky' separates members from non-members; 'safe' is pure noise."""
    rng = np.random.default_rng(4)
    seeds = []
    for seed in range(n_seeds):
        safe = (rng.normal(size=300), rng.normal(size=600))
        leaky = (rng.normal(leak, 1, size=300), rng.normal(size=600))
        seeds.append(SeedCells(seed, {("all", "all"): {"scsa": safe, "full_prefix": leaky}}))
    return seeds


def test_paired_comparison_detects_a_safer_variant():
    per_seed, paired = analyze_setting(_synthetic_seeds(), LOSS_CELLS, n_boot=300,
                                       rng=np.random.default_rng(5))
    row = paired[(paired.comparison == "scsa - full_prefix") & (paired.metric == "auc")].iloc[0]
    assert row.mean_diff < -0.2 and row.ci95_high < 0 and row.a_lower == 5
    assert row.boot_ci95_low < row.mean_diff < row.boot_ci95_high < 0
    assert set(per_seed.variant) == {"scsa", "full_prefix"} and len(per_seed) == 10


def test_null_difference_interval_covers_zero():
    rng = np.random.default_rng(6)
    seeds = [SeedCells(s, {("all", "all"): {
        "scsa": (rng.normal(size=300), rng.normal(size=600)),
        "full_prefix": (rng.normal(size=300), rng.normal(size=600)),
    }}) for s in range(5)]
    _, paired = analyze_setting(seeds, LOSS_CELLS, n_boot=300, rng=np.random.default_rng(7))
    row = paired[(paired.comparison == "scsa - full_prefix") & (paired.metric == "auc")].iloc[0]
    assert row.ci95_low < 0 < row.ci95_high


def test_small_cells_get_no_auc_and_tpr_needs_enough_nonmembers():
    rng = np.random.default_rng(8)
    seeds = [SeedCells(0, {("all", "low"): {"scsa": (rng.normal(size=3), rng.normal(size=50))},
                           ("all", "all"): {"scsa": (rng.normal(size=30), rng.normal(size=50))}})]
    per_seed, _ = analyze_setting(seeds, LOSS_CELLS, n_boot=0)
    low = per_seed[per_seed.bucket == "low"].iloc[0]
    every = per_seed[per_seed.bucket == "all"].iloc[0]
    assert np.isnan(low.auc)
    assert np.isfinite(every.auc) and np.isnan(every.tpr_at_fpr)  # < 100 non-members


def test_pooled_differences_count_every_dataset_n_seed_once():
    per_seed, _ = analyze_setting(_synthetic_seeds(), LOSS_CELLS, n_boot=0)
    both = (per_seed.assign(dataset="adult", n="500"), per_seed.assign(dataset="child", n="500"))
    pooled = pooled_differences(pd.concat(both), LOSS_CELLS)
    row = pooled[(pooled.comparison == "scsa - full_prefix") & (pooled.metric == "auc")
                 & (pooled.n == "ALL")].iloc[0]
    assert row.dataset == "ALL" and row.n_seeds == 10


def test_loss_mi_cells_split_by_subset_and_bucket():
    member_nll = {"bn": np.array([1.0, 2.0, 3.0, 4.0])}
    nonmember_nll = {"bn": np.array([5.0, 6.0, 7.0])}
    cells = loss_mi_cells(member_nll, nonmember_nll,
                          member_bucket=np.array([0, 1, 3, 3]),
                          nonmember_bucket=np.array([3, 1, 0]),
                          member_unique=np.array([True, True, False, True]),
                          nonmember_unique=np.array([True, False, True]))
    np.testing.assert_array_equal(cells[("all", "all")]["bn"][0], [-1, -2, -3, -4])
    np.testing.assert_array_equal(cells[("all", "high")]["bn"][0], [-3, -4])
    np.testing.assert_array_equal(cells[("unique", "high")]["bn"][0], [-4])
    np.testing.assert_array_equal(cells[("unique", "all")]["bn"][1], [-5, -7])
    assert len(cells) == 2 * 5


def _write_scores(path, labels, dup, scores):
    path.mkdir(parents=True)
    arrays = {"scores": scores, "is_member": labels, "loo_duplicates": dup}
    (path / "domias_scores.json").write_text(json.dumps({"random": arrays, "outlier": arrays}))


def test_load_domias_seed_pairs_targets_and_rejects_mismatch(tmp_path):
    labels, dup = [True, True, False, False], [0, 1, 0, 2]
    _write_scores(tmp_path / "scsa", labels, dup, [0.9, 0.1, 0.2, 0.3])
    _write_scores(tmp_path / "full_prefix", labels, dup, [0.5, 0.6, 0.7, 0.8])
    seed = load_domias_seed(0, {"scsa": tmp_path / "scsa", "full_prefix": tmp_path / "full_prefix"})
    member, nonmember = seed.cells[("random", "unique")]["scsa"]
    np.testing.assert_array_equal(member, [0.9])
    np.testing.assert_array_equal(nonmember, [0.2])

    _write_scores(tmp_path / "bn", labels, [0, 0, 0, 2], [0.1, 0.2, 0.3, 0.4])
    with pytest.raises(ValueError, match="targets differ"):
        load_domias_seed(0, {"scsa": tmp_path / "scsa", "bn": tmp_path / "bn"})
