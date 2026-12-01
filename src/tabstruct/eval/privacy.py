"""Membership-inference risk: DOMIAS (van Breugel et al., 2023) and record vulnerability
(Meeus et al., 2023)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve

from tabstruct.baselines.bn_cpt import BNCPTGenerator
from tabstruct.structure.learn_bn import learn_bn


def vulnerability_scores(
    train: pd.DataFrame,
    k: int = 5,
    block: int = 1024,
    targets: pd.DataFrame | None = None,
) -> np.ndarray:
    """Mean cosine distance to the k nearest rows in `train` (one-hot encoding).

    With no `targets`, score every training row and exclude its own row. If `targets` is
    provided, score those rows against `train` without self-exclusion. Higher means more
    isolated and therefore more vulnerable under the nearest-neighbor heuristic.

    Every one-hot row has exactly d ones, so cosine similarity is the fraction of
    matching columns; similarities are computed in blocks of rows to bound memory.
    """
    if list(train.columns) != list((train if targets is None else targets).columns):
        raise ValueError("train and targets must have identical columns in the same order")
    if len(train) < 1 or (targets is not None and targets.empty):
        raise ValueError("train and targets must contain rows")
    if k < 1:
        raise ValueError("k must be positive")
    d = train.shape[1]
    k_eff = min(k, len(train) - (1 if targets is None else 0))
    if k_eff < 1:
        raise ValueError("at least two training rows are required for self-excluded scores")

    query = train if targets is None else targets
    combined = pd.concat([train, query], ignore_index=True).to_numpy(dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(combined.max(axis=0) + 1)[:-1]])
    dims = int((combined.max(axis=0) + 1).sum())
    reference_onehot = np.zeros((len(train), dims), dtype=np.float32)
    ref_x = train.to_numpy(dtype=np.int64)
    reference_onehot[np.arange(len(train))[:, None], ref_x + offsets] = 1.0
    query_x = query.to_numpy(dtype=np.int64)
    scores = np.empty(len(query), dtype=np.float64)
    for start in range(0, len(query), block):
        end = min(start + block, len(query))
        q_onehot = np.zeros((end - start, dims), dtype=np.float32)
        q_onehot[np.arange(end - start)[:, None], query_x[start:end] + offsets] = 1.0
        sim = q_onehot @ reference_onehot.T / d
        if targets is None:
            rows = np.arange(end - start)
            sim[rows, start + rows] = -np.inf
        nearest = np.partition(sim, -k_eff, axis=1)[:, -k_eff:]
        scores[start:end] = 1.0 - nearest.mean(axis=1)
    return scores


def select_membership_targets(
    train: pd.DataFrame,
    test: pd.DataFrame,
    count: int,
    seed: int,
    k: int = 5,
) -> tuple[dict[str, pd.DataFrame], np.ndarray]:
    """Member/non-member MI targets: `random` and top-vulnerability `outlier` sets.

    Returns `({"random": df, "outlier": df}, labels)`. Each frame has `count` members
    (rows of `train`) followed by `count` non-members (rows of `test`); `labels` marks
    members with True.

    Outlier targets are the top-`count` rows by `vulnerability_scores` (against `train`,
    with self-exclusion for members). They are taken from two candidate pools of
    **equal size** m = min(len(train), len(test)), each a seeded random subset. If the
    pools differed in size, the top of the larger pool would be more extreme, and a
    generator that never saw `train` could still separate the two groups.
    """
    count = min(count, len(train), len(test))
    if count < 1:
        raise ValueError("count must be positive and both tables must contain rows")
    rng = np.random.default_rng(np.random.SeedSequence([seed, 47021]))
    random_members = rng.choice(len(train), size=count, replace=False)
    random_nonmembers = rng.choice(len(test), size=count, replace=False)

    pool_size = min(len(train), len(test))
    member_pool = np.sort(rng.choice(len(train), size=pool_size, replace=False))
    nonmember_pool = np.sort(rng.choice(len(test), size=pool_size, replace=False))
    member_vulnerability = vulnerability_scores(train, k=k)[member_pool]
    nonmember_vulnerability = vulnerability_scores(train, k=k, targets=test.iloc[nonmember_pool])
    outlier_members = member_pool[np.argsort(-member_vulnerability, kind="stable")[:count]]
    outlier_nonmembers = nonmember_pool[np.argsort(-nonmember_vulnerability, kind="stable")[:count]]

    targets = {
        "random": pd.concat(
            [train.iloc[random_members], test.iloc[random_nonmembers]], ignore_index=True
        ),
        "outlier": pd.concat(
            [train.iloc[outlier_members], test.iloc[outlier_nonmembers]], ignore_index=True
        ),
    }
    labels = np.r_[np.ones(count, dtype=bool), np.zeros(count, dtype=bool)]
    return targets, labels


UNIQUE_SUBSET_RULE = (
    "targets with no other identical training row (leave-one-out count 0); "
    "the same rule is applied to members and non-members"
)


def loo_duplicate_counts(
    train: pd.DataFrame,
    targets: pd.DataFrame,
    is_member: np.ndarray,
) -> np.ndarray:
    """Number of *other* training rows exactly equal to each target row.

    For a non-member this is the number of identical rows in `train`; for a member the
    row itself is subtracted (leave-one-out). A target with a positive count has the same
    values as some training row other than itself, so no attack that sees only the row's
    values can tell whether that target is a member.
    """
    if list(train.columns) != list(targets.columns):
        raise ValueError("train and targets must have identical columns in the same order")
    labels = np.asarray(is_member, dtype=bool)
    if labels.shape != (len(targets),):
        raise ValueError("is_member must have one entry per target row")
    counts = train.value_counts(sort=False, dropna=False)
    matches = counts.reindex(pd.MultiIndex.from_frame(targets), fill_value=0).to_numpy()
    matches = matches.astype(np.int64) - labels.astype(np.int64)
    if (matches < 0).any():
        raise ValueError("a target marked as a member does not occur in train")
    return matches


def duplicate_rates(loo_duplicates: np.ndarray, is_member: np.ndarray) -> dict[str, float]:
    """Fraction of members / non-members that have another identical training row."""
    dup = np.asarray(loo_duplicates) > 0
    labels = np.asarray(is_member, dtype=bool)
    return {
        "dup_rate_member": float(dup[labels].mean()),
        "dup_rate_nonmember": float(dup[~labels].mean()),
    }


def unique_subset_auc(
    scores: np.ndarray,
    is_member: np.ndarray,
    loo_duplicates: np.ndarray,
) -> dict[str, float | int | str | None]:
    """Membership AUC on targets whose row is unique in train (see UNIQUE_SUBSET_RULE).

    The rule is symmetric. Dropping only duplicated non-members would leave non-members
    rarer than members, and then row frequency alone (independent of the generator)
    would separate the two groups. (A member is checked against n-1 other rows and a
    non-member against n rows; the resulting shift is O(p(x)) and negligible for the
    rare rows that pass the filter.) Only AUC is reported: after filtering, a 1% FPR
    threshold corresponds to less than one non-member per seed.
    """
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(is_member, dtype=bool)
    keep = np.asarray(loo_duplicates) == 0
    if not (scores.shape == labels.shape == keep.shape):
        raise ValueError("scores, is_member and loo_duplicates must have equal shapes")
    kept_labels = labels[keep]
    n_members, n_nonmembers = int(kept_labels.sum()), int((~kept_labels).sum())
    auc = (
        float(roc_auc_score(kept_labels, scores[keep]))
        if n_members and n_nonmembers else None
    )
    return {"auc": auc, "n_members": n_members, "n_nonmembers": n_nonmembers,
            "rule": UNIQUE_SUBSET_RULE}


def domias_scores(
    targets: pd.DataFrame,
    synth: pd.DataFrame,
    reference: pd.DataFrame,
    cardinalities: list[int],
    estimator: str = "bn",
    max_indegree: int = 3,
    equivalent_sample_size: float = 1.0,
) -> np.ndarray:
    """Return log density-ratio scores log p_G(x) - log p_R(x).

    The same smoothed-BN procedure is independently fit to the synthetic and fixed
    reference tables. Higher scores indicate greater membership risk. Working in log
    space avoids numerical underflow for high-dimensional discrete rows.

    `cardinalities` are the schema's per-column category counts (original column order).
    They must be passed explicitly rather than inferred from the observed codes: the BDeu
    pseudo-count ess / (r * q) depends on r, so inferring r would smooth each generator's
    density differently depending on which categories its samples happen to contain.
    """
    if estimator != "bn":
        raise ValueError("only estimator='bn' is currently implemented")
    columns = list(synth.columns)
    if list(reference.columns) != columns or list(targets.columns) != columns:
        raise ValueError("targets, synth and reference must have the same ordered columns")
    if synth.empty or reference.empty or targets.empty:
        raise ValueError("targets, synth and reference must all contain rows")
    if len(cardinalities) != len(columns):
        raise ValueError("cardinalities must have one entry per column")
    cards = [int(card) for card in cardinalities]
    for column, card in zip(columns, cards):
        values = pd.concat([synth[column], reference[column], targets[column]])
        if not np.issubdtype(values.dtype, np.integer) or (values < 0).any():
            raise ValueError(f"column {column!r} must contain non-negative integer codes")
        if (values >= card).any():
            raise ValueError(f"column {column!r} contains a code >= its cardinality {card}")

    graph_g = learn_bn(synth, max_indegree=max_indegree)
    graph_r = learn_bn(reference, max_indegree=max_indegree)
    model_g = BNCPTGenerator(
        graph_g, prior="BDeu", equivalent_sample_size=equivalent_sample_size
    ).fit(synth, cards)
    model_r = BNCPTGenerator(
        graph_r, prior="BDeu", equivalent_sample_size=equivalent_sample_size
    ).fit(reference, cards)
    return model_g.log_prob(targets).sum(axis=1) - model_r.log_prob(targets).sum(axis=1)


def tpr_at_fpr(scores: np.ndarray, is_member: np.ndarray, fpr: float = 0.01) -> float:
    """Maximum observed TPR at a threshold whose empirical FPR does not exceed `fpr`."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(is_member, dtype=bool)
    if scores.ndim != 1 or labels.shape != scores.shape:
        raise ValueError("scores and is_member must be one-dimensional arrays of equal length")
    if not 0 < fpr < 1:
        raise ValueError("fpr must be between 0 and 1")
    if not np.isfinite(scores).all():
        raise ValueError("scores must be finite")
    if labels.all() or (~labels).all():
        raise ValueError("both members and non-members are required")
    fprs, tprs, _ = roc_curve(labels, scores)
    return float(tprs[fprs <= fpr].max())


def membership_metrics(scores: np.ndarray, is_member: np.ndarray, fpr: float = 0.01) -> dict[str, float]:
    """AUC and low-FPR detection rate for member-positive scores."""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(is_member, dtype=bool)
    if labels.all() or (~labels).all():
        raise ValueError("both members and non-members are required")
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "tpr_at_fpr": tpr_at_fpr(scores, labels, fpr),
    }
