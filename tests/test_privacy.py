"""Membership-inference evaluation: vulnerability, TPR@FPR, DOMIAS, and a null-generator
end-to-end check. Target selection and duplicate handling are in test_stage4_eval.py."""

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import roc_auc_score

from tabstruct.eval.privacy import (
    KDE_BANDWIDTHS,
    dcr_scores,
    domias_scores,
    kde_domias_scores,
    kde_log_density,
    membership_metrics,
    select_kde_bandwidth,
    select_membership_targets,
    tpr_at_fpr,
    vulnerability_scores,
)

# --- vulnerability scores -----------------------------------------------------------


def _brute_force_vulnerability(train, query, k, self_exclude):
    sim = (query[:, None, :] == train[None, :, :]).mean(axis=2)  # fraction of matching columns
    if self_exclude:
        np.fill_diagonal(sim, -np.inf)
    return 1.0 - np.sort(sim, axis=1)[:, -k:].mean(axis=1)


@pytest.mark.parametrize("k", [1, 3, 5])
def test_vulnerability_matches_brute_force(k):
    rng = np.random.default_rng(k)
    train = pd.DataFrame(rng.integers(0, 4, size=(120, 6)), columns=list("abcdef"))
    query = pd.DataFrame(rng.integers(0, 5, size=(40, 6)), columns=list("abcdef"))
    x, q = train.to_numpy(), query.to_numpy()
    np.testing.assert_allclose(
        vulnerability_scores(train, k=k, block=17), _brute_force_vulnerability(x, x, k, True),
        atol=1e-6,  # similarities are computed in float32
    )
    np.testing.assert_allclose(
        vulnerability_scores(train, k=k, targets=query, block=7),
        _brute_force_vulnerability(x, q, k, False),
        atol=1e-6,
    )


def test_vulnerability_self_exclusion_and_duplicates():
    train = pd.DataFrame({"a": [0, 0, 1], "b": [0, 0, 1]})
    # Rows 0 and 1 are duplicates: each one's nearest *other* row is identical -> 0.
    # Row 2 shares no column with anything else -> 1.
    np.testing.assert_allclose(vulnerability_scores(train, k=1), [0.0, 0.0, 1.0])
    # A target identical to a training row is not self-excluded.
    target = pd.DataFrame({"a": [1], "b": [1]})
    np.testing.assert_allclose(vulnerability_scores(train, k=1, targets=target), [0.0])


def test_vulnerability_validates_inputs():
    train = pd.DataFrame({"a": [0, 1]})
    with pytest.raises(ValueError, match="identical columns"):
        vulnerability_scores(train, targets=pd.DataFrame({"b": [0]}))
    with pytest.raises(ValueError, match="k must be positive"):
        vulnerability_scores(train, k=0)
    with pytest.raises(ValueError, match="at least two training rows"):
        vulnerability_scores(pd.DataFrame({"a": [0]}))


# --- TPR at fixed FPR and AUC -------------------------------------------------------


def test_tpr_at_fpr_boundary_is_inclusive():
    nonmembers = np.arange(100.0)
    members = np.array([150.0, 120.0, 98.5, 50.0])
    scores = np.r_[members, nonmembers]
    labels = np.r_[np.ones(4, bool), np.zeros(100, bool)]
    # Threshold 98.5 admits 1/100 false positives (allowed at 1%) and 3/4 members.
    assert tpr_at_fpr(scores, labels, fpr=0.01) == pytest.approx(0.75)
    # At 0.5% no false positive is allowed: only the members above 99 count.
    assert tpr_at_fpr(scores, labels, fpr=0.005) == pytest.approx(0.5)


def test_tpr_at_fpr_extremes():
    labels = np.r_[np.ones(50, bool), np.zeros(50, bool)]
    perfect = np.r_[np.ones(50), np.zeros(50)]
    assert tpr_at_fpr(perfect, labels) == 1.0
    assert tpr_at_fpr(-perfect, labels) == 0.0
    assert membership_metrics(perfect, labels) == {"auc": 1.0, "tpr_at_fpr": 1.0}


def test_membership_metrics_auc_matches_sklearn():
    rng = np.random.default_rng(0)
    labels = rng.random(300) < 0.5
    scores = rng.normal(size=300) + labels
    assert membership_metrics(scores, labels)["auc"] == pytest.approx(roc_auc_score(labels, scores))


def test_membership_metrics_reject_bad_inputs():
    with pytest.raises(ValueError, match="both members and non-members"):
        membership_metrics(np.zeros(4), np.ones(4, bool))
    with pytest.raises(ValueError, match="finite"):
        tpr_at_fpr(np.array([0.0, np.inf]), np.array([True, False]))
    with pytest.raises(ValueError, match="fpr"):
        tpr_at_fpr(np.array([0.0, 1.0]), np.array([True, False]), fpr=0.0)
    with pytest.raises(ValueError, match="equal length"):
        tpr_at_fpr(np.zeros(3), np.array([True, False]))


# --- DOMIAS -------------------------------------------------------------------------

D, CARD = 8, 4


def _sample_chain(n: int, seed: int) -> pd.DataFrame:
    """Skewed Markov chain x0 -> x1 -> ...: a known BN with many rare rows."""
    rng = np.random.default_rng(seed)
    p0 = np.array([0.6, 0.25, 0.1, 0.05])
    trans = np.full((CARD, CARD), 0.04)
    np.fill_diagonal(trans, 0.88)
    x = np.empty((n, D), dtype=np.int64)
    x[:, 0] = rng.choice(CARD, n, p=p0)
    for j in range(1, D):
        u = rng.random(n)[:, None]
        x[:, j] = (u > trans[x[:, j - 1]].cumsum(axis=1)).sum(axis=1)
    return pd.DataFrame(x, columns=[f"c{j}" for j in range(D)])


def test_domias_is_antisymmetric_in_synth_and_reference():
    """Same estimator on both sides: swapping the two tables negates the log ratio."""
    a, b, targets = _sample_chain(300, 0), _sample_chain(500, 1), _sample_chain(40, 2)
    cards = [CARD] * D
    forward = domias_scores(targets, a, b, cardinalities=cards)
    np.testing.assert_allclose(domias_scores(targets, b, a, cardinalities=cards), -forward)
    np.testing.assert_allclose(domias_scores(targets, a, a, cardinalities=cards), 0.0)


def test_domias_rejects_bad_inputs():
    a = _sample_chain(50, 0)
    cards = [CARD] * D
    with pytest.raises(ValueError, match="estimator"):
        domias_scores(a, a, a, cardinalities=cards, estimator="kde")
    with pytest.raises(ValueError, match="same ordered columns"):
        domias_scores(a, a, a[a.columns[::-1]], cardinalities=cards)
    with pytest.raises(ValueError, match="contain rows"):
        domias_scores(a.iloc[:0], a, a, cardinalities=cards)
    with pytest.raises(ValueError, match="non-negative integer"):
        domias_scores(a, a.astype(float), a, cardinalities=cards)


def test_domias_null_generator_is_chance_and_memorizer_is_detected():
    """End-to-end MI pipeline on a known BN.

    Null: synthetic rows are fresh samples from the true distribution, so the generator
    holds no information about which rows were in `train`. Random and outlier targets
    must both give AUC ~0.5. A selection bias between member and non-member targets
    would show up here as AUC away from 0.5 even though nothing leaks.
    Positive control: a generator that releases `train` itself must be detected, so the
    test has power.
    """
    reference = _sample_chain(2000, 999)
    cards = [CARD] * D
    aucs = {"null_random": [], "null_outlier": [], "memorizer_random": []}
    for seed in range(12):
        train, test = _sample_chain(200, seed), _sample_chain(5000, 100 + seed)
        fresh = _sample_chain(200, 200 + seed)
        targets, labels = select_membership_targets(train, test, count=50, seed=seed)

        def auc(frame, synth, labels=labels):
            return membership_metrics(domias_scores(frame, synth, reference, cards), labels)["auc"]

        aucs["null_random"].append(auc(targets["random"], fresh))
        aucs["null_outlier"].append(auc(targets["outlier"], fresh))
        aucs["memorizer_random"].append(auc(targets["random"], train))
    mean = {name: float(np.mean(values)) for name, values in aucs.items()}
    # Observed with 12 seeds at several seed offsets: null 0.48-0.51, memorizer 0.62-0.65.
    assert abs(mean["null_random"] - 0.5) < 0.06, mean
    assert abs(mean["null_outlier"] - 0.5) < 0.06, mean
    assert mean["memorizer_random"] > 0.58, mean
    assert mean["memorizer_random"] - mean["null_random"] > 0.08, mean


# --- structure-free attacks: product-kernel DOMIAS and DCR -------------------------


def _brute_force_kde(data, query, cards, bandwidth, exclude=None):
    out = []
    for q, x in enumerate(query):
        terms = []
        for i, y in enumerate(data):
            if exclude is not None and exclude[q] == i:
                continue
            k = [1.0 if c == 1 else (1 - bandwidth if a == b else bandwidth / (c - 1))
                 for a, b, c in zip(x, y, cards)]
            terms.append(np.prod(k))
        out.append(np.log(np.mean(terms)))
    return np.array(out)


@pytest.mark.parametrize("bandwidth", [0.01, 0.2, 0.45])
def test_kde_log_density_matches_brute_force(bandwidth):
    rng = np.random.default_rng(3)
    cards = [2, 3, 1, 4]  # includes a constant column
    data = pd.DataFrame(np.column_stack([rng.integers(0, c, 40) for c in cards]), columns=list("abcd"))
    query = pd.DataFrame(np.column_stack([rng.integers(0, c, 9) for c in cards]), columns=list("abcd"))
    np.testing.assert_allclose(
        kde_log_density(data, query, cards, bandwidth, block=4),
        _brute_force_kde(data.to_numpy(), query.to_numpy(), cards, bandwidth),
    )
    rows = np.array([0, 5, 39, -1])  # leave-one-out for the first three, none for the last
    np.testing.assert_allclose(
        kde_log_density(data, data.iloc[[0, 5, 39, 7]], cards, bandwidth, exclude=rows),
        _brute_force_kde(data.to_numpy(), data.iloc[[0, 5, 39, 7]].to_numpy(), cards,
                         bandwidth, exclude=rows),
    )


def test_kde_density_is_normalized():
    cards = [2, 3, 2]
    rng = np.random.default_rng(0)
    data = pd.DataFrame(np.column_stack([rng.integers(0, c, 15) for c in cards]), columns=list("abc"))
    grid = pd.DataFrame(np.array(np.meshgrid(*[range(c) for c in cards])).reshape(3, -1).T,
                        columns=list("abc"))
    total = np.exp(kde_log_density(data, grid, cards, 0.1)).sum()
    assert total == pytest.approx(1.0)


def test_kde_bandwidth_selection_and_validation():
    rng = np.random.default_rng(1)
    cards = [3] * 5
    noisy = pd.DataFrame(rng.integers(0, 3, (300, 5)), columns=list("abcde"))
    # Many exact copies of a few rows: leave-one-out likes a narrow kernel.
    copies = pd.DataFrame(np.repeat(rng.integers(0, 3, (10, 5)), 30, axis=0), columns=list("abcde"))
    assert select_kde_bandwidth(copies, cards) < select_kde_bandwidth(noisy, cards)
    assert select_kde_bandwidth(noisy, cards) in KDE_BANDWIDTHS
    with pytest.raises(ValueError, match="bandwidth"):
        kde_log_density(noisy, noisy, cards, 0.5)
    with pytest.raises(ValueError, match="0..cardinality-1"):
        kde_log_density(noisy, noisy, [2] * 5, 0.1)


def test_dcr_scores_match_brute_force():
    rng = np.random.default_rng(4)
    cards = [3, 2, 4, 2]
    synth = pd.DataFrame(np.column_stack([rng.integers(0, c, 25) for c in cards]), columns=list("abcd"))
    targets = pd.concat([synth.iloc[[0, 0, 3]],
                         pd.DataFrame(np.column_stack([rng.integers(0, c, 6) for c in cards]),
                                      columns=list("abcd"))], ignore_index=True)
    s, t = synth.to_numpy(), targets.to_numpy()
    distance = (t[:, None, :] != s[None, :, :]).sum(axis=2)
    nearest = distance.min(axis=1)
    expected = -nearest + (distance == nearest[:, None]).sum(axis=1) / (len(s) + 1)
    np.testing.assert_allclose(dcr_scores(targets, synth, cards, block=4), expected)
    # An exact copy beats every row at distance >= 1, whatever the counts.
    assert dcr_scores(synth.iloc[[0]], synth, cards)[0] > -1


@pytest.mark.parametrize("attack", ["kde", "dcr"])
def test_structure_free_attacks_null_is_chance_and_memorizer_is_detected(attack):
    """Same null / positive-control design as the BN DOMIAS test above. On random
    targets DCR is weak by design: common rows recur, so non-members also have exact
    copies in the released table. Isolated (outlier) members of a memorizer are the
    rows DCR must catch."""
    reference = _sample_chain(2000, 999)
    cards = [CARD] * D
    aucs = {"null_random": [], "null_outlier": [], "memorizer_random": [],
            "memorizer_outlier": []}
    for seed in range(12):
        train, test = _sample_chain(200, seed), _sample_chain(5000, 100 + seed)
        fresh = _sample_chain(200, 200 + seed)
        targets, labels = select_membership_targets(train, test, count=50, seed=seed)

        def auc(frame, synth, labels=labels):
            if attack == "kde":
                scores, _ = kde_domias_scores(frame, synth, reference, cards)
            else:
                scores = dcr_scores(frame, synth, cards)
            return membership_metrics(scores, labels)["auc"]

        aucs["null_random"].append(auc(targets["random"], fresh))
        aucs["null_outlier"].append(auc(targets["outlier"], fresh))
        aucs["memorizer_random"].append(auc(targets["random"], train))
        aucs["memorizer_outlier"].append(auc(targets["outlier"], train))
    mean = {name: float(np.mean(values)) for name, values in aucs.items()}
    assert abs(mean["null_random"] - 0.5) < 0.06, mean
    assert abs(mean["null_outlier"] - 0.5) < 0.06, mean
    assert mean["memorizer_random"] - mean["null_random"] > (0.1 if attack == "kde" else 0.05), mean
    assert mean["memorizer_outlier"] > 0.75, mean
