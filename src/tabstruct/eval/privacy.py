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

    model_g = fit_bn_density(synth, cards, max_indegree, equivalent_sample_size)
    model_r = fit_bn_density(reference, cards, max_indegree, equivalent_sample_size)
    return model_g.log_prob(targets).sum(axis=1) - model_r.log_prob(targets).sum(axis=1)


def fit_bn_density(
    data: pd.DataFrame,
    cardinalities: list[int],
    max_indegree: int = 3,
    equivalent_sample_size: float = 1.0,
) -> BNCPTGenerator:
    """The DOMIAS BN density: BIC hill climbing on `data`, then BDeu-smoothed CPTs.
    `log_prob(df).sum(1)` gives log p(x) per row."""
    graph = learn_bn(data, max_indegree=max_indegree)
    return BNCPTGenerator(
        graph, prior="BDeu", equivalent_sample_size=equivalent_sample_size
    ).fit(data, [int(card) for card in cardinalities])


# ------------------------------------------------- structure-free black-box attacks

# Aitchison-Aitken bandwidths searched by `select_kde_bandwidth` (lambda < 1/2 keeps a
# match more likely than any single mismatch even for binary columns).
KDE_BANDWIDTHS = (0.001, 0.003, 0.01, 0.03, 0.1, 0.2, 0.3, 0.4)


def _onehot(x: np.ndarray, cardinalities: list[int], weights: np.ndarray | None = None) -> np.ndarray:
    """[N, d] codes -> [N, sum(cards)] float64 one-hot; `weights[j]` scales column j."""
    cards = np.asarray(cardinalities, dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(cards)[:-1]])
    out = np.zeros((len(x), int(cards.sum())))
    values = np.ones(x.shape) if weights is None else np.broadcast_to(weights, x.shape)
    out[np.arange(len(x))[:, None], x + offsets] = values
    return out


def _check_codes(frames: list[pd.DataFrame], cardinalities: list[int]) -> list[np.ndarray]:
    columns = list(frames[0].columns)
    if any(list(f.columns) != columns for f in frames):
        raise ValueError("all tables must have the same ordered columns")
    if any(f.empty for f in frames):
        raise ValueError("all tables must contain rows")
    if len(cardinalities) != len(columns):
        raise ValueError("cardinalities must have one entry per column")
    arrays = [f.to_numpy(dtype=np.int64) for f in frames]
    cards = np.asarray(cardinalities)
    if any(((a < 0) | (a >= cards)).any() for a in arrays):
        raise ValueError("codes must lie in 0..cardinality-1")
    return arrays


def kde_log_density(
    data: pd.DataFrame,
    query: pd.DataFrame,
    cardinalities: list[int],
    bandwidth: float,
    exclude: np.ndarray | None = None,
    block: int = 512,
) -> np.ndarray:
    """log p(query) under an Aitchison-Aitken product-kernel density fit on `data`.

    p(x) = mean_i prod_j k_j(x_j, y_ij), with k_j = 1 - bandwidth on a match and
    bandwidth / (K_j - 1) on a mismatch (K_j categories; a constant column contributes 1).
    The density has no structure, unlike the DOMIAS BN. `exclude[q]` (optional) is the
    index of a `data` row to leave out for query row q (leave-one-out); -1 keeps all rows.
    """
    if not 0 < bandwidth < 0.5:
        raise ValueError("bandwidth must be in (0, 0.5)")
    y, q = _check_codes([data, query], cardinalities)
    cards = np.asarray(cardinalities, dtype=float)
    multi = cards > 1
    mismatch = np.where(multi, np.log(bandwidth / np.maximum(cards - 1, 1)), 0.0)
    gain = np.where(multi, np.log1p(-bandwidth) - mismatch, 0.0)  # added per matching column
    weighted = _onehot(y, cardinalities, gain)
    n_kept = len(y) - (0 if exclude is None else (np.asarray(exclude) >= 0).astype(int))
    out = np.empty(len(q))
    for start in range(0, len(q), block):
        end = min(start + block, len(q))
        logk = _onehot(q[start:end], cardinalities) @ weighted.T + mismatch.sum()
        if exclude is not None:
            rows = np.arange(end - start)
            idx = np.asarray(exclude[start:end])
            logk[rows[idx >= 0], idx[idx >= 0]] = -np.inf
        top = logk.max(axis=1, keepdims=True)
        out[start:end] = top[:, 0] + np.log(np.exp(logk - top).sum(axis=1))
    return out - np.log(n_kept)


def select_kde_bandwidth(
    data: pd.DataFrame,
    cardinalities: list[int],
    grid: tuple[float, ...] = KDE_BANDWIDTHS,
    max_rows: int = 1000,
    seed: int = 0,
) -> float:
    """Bandwidth with the highest leave-one-out log-likelihood on (a seeded subsample of
    at most `max_rows` of) `data`. Uses only the table the density is fit on."""
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(len(data), size=min(max_rows, len(data)), replace=False))
    query = data.iloc[rows]
    scores = [kde_log_density(data, query, cardinalities, b, exclude=rows).sum() for b in grid]
    return float(grid[int(np.argmax(scores))])


def kde_domias_scores(
    targets: pd.DataFrame,
    synth: pd.DataFrame,
    reference: pd.DataFrame,
    cardinalities: list[int],
    synth_bandwidth: float | None = None,
    reference_bandwidth: float | None = None,
    seed: int = 0,
) -> tuple[np.ndarray, dict[str, float]]:
    """DOMIAS log density ratio with the product-kernel density for both tables.

    Each bandwidth is selected on its own table unless given (the reference one can be
    cached across generators). Returns (scores, {"synth_bandwidth", "reference_bandwidth"}).
    """
    if synth_bandwidth is None:
        synth_bandwidth = select_kde_bandwidth(synth, cardinalities, seed=seed)
    if reference_bandwidth is None:
        reference_bandwidth = select_kde_bandwidth(reference, cardinalities, seed=seed)
    scores = (kde_log_density(synth, targets, cardinalities, synth_bandwidth)
              - kde_log_density(reference, targets, cardinalities, reference_bandwidth))
    return scores, {"synth_bandwidth": synth_bandwidth, "reference_bandwidth": reference_bandwidth}


def dcr_scores(
    targets: pd.DataFrame,
    synth: pd.DataFrame,
    cardinalities: list[int],
    block: int = 512,
) -> np.ndarray:
    """Distance-to-closest-record attack: -(Hamming distance to the nearest synthetic row)
    plus count / (len(synth) + 1), where count is the number of synthetic rows at that
    distance. The count term is < 1, so it only breaks ties between equal distances (a row
    reproduced three times scores above one reproduced once). Higher = more likely member.
    """
    s, t = _check_codes([synth, targets], cardinalities)
    synth_onehot = _onehot(s, cardinalities)
    out = np.empty(len(t))
    for start in range(0, len(t), block):
        end = min(start + block, len(t))
        distance = t.shape[1] - np.rint(_onehot(t[start:end], cardinalities) @ synth_onehot.T)
        nearest = distance.min(axis=1)
        count = (distance == nearest[:, None]).sum(axis=1)
        out[start:end] = -nearest + count / (len(s) + 1)
    return out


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
