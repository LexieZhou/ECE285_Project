"""Paired membership-inference comparisons between generators (RQ4).

Two attacks, both scored so that higher means "more likely a member":

* **Loss-based MI** (white box): every training row (member) against every test row
  (non-member), scored by -NLL of the whole row under the released model. This is the
  attack under which Stage 2 found `full_prefix` leakier than `bn`. SCSA rows must have
  been evaluated with raw support (`scsa_eval_support == "raw"`, PLAN.md Phase 3).
* **DOMIAS** (black box): the target scores saved by `scripts/run_stage4.py` in each
  run's `domias_scores.json`.

Within one (dataset, n, seed) every variant is attacked on the same rows: the training
split, the test split and the MI targets depend only on the seed. Variants are therefore
compared by paired differences, AUC(a) - AUC(b) per seed (negative = a is safer):

* mean and 95% t-interval over seeds (the project's usual protocol; primary),
* `a_lower`: seeds where a has the lower AUC, and a two-sided Wilcoxon p-value,
* a hierarchical bootstrap interval: resample seeds, and within a seed members and
  non-members (Poisson weights, the *same* draw for both variants, so row-sampling noise
  cancels in the difference). With 5 seeds a cluster bootstrap is somewhat optimistic,
  so read it as secondary.

`pooled_differences` adds rows that pool the seed-level differences of every (dataset, n)
(`dataset == "ALL"`), which is where 5 seeds per setting stop being the bottleneck.
"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.metrics import roc_auc_score

from tabstruct.eval.compare import mean_ci, n_sort_key
from tabstruct.eval.nll import SUPPORT_BUCKETS, bucket_index
from tabstruct.eval.privacy import loo_duplicate_counts, tpr_at_fpr

# (name, a, b): rows report a - b, so a negative AUC difference means a leaks less.
MI_COMPARISONS = [
    ("scsa - full_prefix", "scsa", "full_prefix"),
    ("scsa - bn", "scsa", "bn"),
    ("bn - full_prefix", "bn", "full_prefix"),
    ("scsa - scsa_const_gate", "scsa", "scsa_const_gate"),
    ("scsa_no_loo - scsa", "scsa_no_loo", "scsa"),
    ("scsa_two_comp - scsa", "scsa_two_comp", "scsa"),
    ("scsa_hard_backoff - scsa", "scsa_hard_backoff", "scsa"),
    ("scsa_hard_backoff - full_prefix", "scsa_hard_backoff", "full_prefix"),
    ("bn_bdeu - full_prefix", "bn_bdeu", "full_prefix"),
    ("bn_val - full_prefix", "bn_val", "full_prefix"),
    ("bn_val - bn", "bn_val", "bn"),
    ("bn_val - scsa", "bn_val", "scsa"),
    ("scsa_const_gate_bnval - full_prefix", "scsa_const_gate_bnval", "full_prefix"),
    ("scsa_const_gate_bnval - bn_val", "scsa_const_gate_bnval", "bn_val"),
    ("scsa_const_gate_bnval - scsa_const_gate", "scsa_const_gate_bnval", "scsa_const_gate"),
    # P4 (stage 5 runs): criterion C4 in PLAN.md.
    ("P4-C4: stack - full_prefix", "stack", "full_prefix"),
    ("P4-C4: stack - ens_full_prefix", "stack", "ens_full_prefix"),
    ("stack - bn_val", "stack", "bn_val"),
    ("stack4 - stack", "stack4", "stack"),
    ("ens_full_prefix - full_prefix", "ens_full_prefix", "full_prefix"),
    ("smote - full_prefix", "smote", "full_prefix"),
    ("tvae - full_prefix", "tvae", "full_prefix"),
]
# A cell's AUC is reported only with at least this many members and non-members.
MIN_GROUP = 5
LOSS_CELLS = ("subset", "bucket")
DOMIAS_CELLS = ("targets", "subset")

Scores = dict[str, tuple[np.ndarray, np.ndarray]]  # variant -> (member, non-member scores)


@dataclass
class SeedCells:
    """Attack scores of one (dataset, n, seed); `cells` maps a cell key (e.g.
    ("all", "low")) to the scores of every variant on the same rows."""

    seed: int
    cells: dict[tuple[str, ...], Scores]


# --------------------------------------------------------------------------- AUC


def weighted_auc(
    member: np.ndarray,
    nonmember: np.ndarray,
    member_weights: np.ndarray,
    nonmember_weights: np.ndarray,
) -> np.ndarray:
    """Mann-Whitney AUC (ties count 1/2) with row weights.

    `member_weights` [B, n1] and `nonmember_weights` [B, n0] give B weightings of the same
    rows (e.g. bootstrap counts); returns [B]. With all weights 1 this is
    `roc_auc_score`. O(B * (n0 + n1)) after one sort, so bootstraps need no re-sorting.
    """
    member = np.asarray(member, dtype=float)
    nonmember = np.asarray(nonmember, dtype=float)
    order = np.argsort(nonmember, kind="stable")
    sorted_nonmember = nonmember[order]
    below_index = np.searchsorted(sorted_nonmember, member, side="left")
    tie_end_index = np.searchsorted(sorted_nonmember, member, side="right")
    w0 = np.asarray(nonmember_weights, dtype=float)[:, order]
    w1 = np.asarray(member_weights, dtype=float)
    cumulative = np.concatenate([np.zeros((len(w0), 1)), np.cumsum(w0, axis=1)], axis=1)
    below = cumulative[:, below_index]
    ties = cumulative[:, tie_end_index] - below
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w1 * (below + 0.5 * ties)).sum(1) / (w1.sum(1) * w0.sum(1))


def bootstrap_auc_draws(
    scores: Scores, n_boot: int, rng: np.random.Generator, chunk: int = 128
) -> dict[str, np.ndarray]:
    """`n_boot` Poisson-bootstrap AUCs per variant, using the same row weights for every
    variant (so differences between variants are paired). Draws whose weights leave no
    member or no non-member are nan."""
    if not scores:
        return {}
    n1, n0 = (len(a) for a in next(iter(scores.values())))
    if any(len(m) != n1 or len(nm) != n0 for m, nm in scores.values()):
        raise ValueError("every variant must be scored on the same members and non-members")
    out = {variant: np.empty(n_boot) for variant in scores}
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        w1 = rng.poisson(1.0, size=(size, n1))
        w0 = rng.poisson(1.0, size=(size, n0))
        for variant, (member, nonmember) in scores.items():
            out[variant][start:start + size] = weighted_auc(member, nonmember, w1, w0)
    return out


def hierarchical_interval(
    diff_draws: list[np.ndarray], rng: np.random.Generator, level: float = 0.95
) -> tuple[float, float, float]:
    """Interval for the mean over seeds of a paired AUC difference.

    `diff_draws[s]` holds within-seed bootstrap draws of AUC(a) - AUC(b) for seed s. Each
    replicate resamples seeds with replacement and takes one random within-seed draw per
    picked seed. Returns (low, high, fraction of replicates >= 0).
    """
    draws = np.stack(diff_draws)
    n_seeds, n_boot = draws.shape
    picked = draws[rng.integers(n_seeds, size=(n_boot, n_seeds)),
                   rng.integers(n_boot, size=(n_boot, n_seeds))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # all-nan replicate -> nan
        replicates = np.nanmean(picked, axis=1)
    replicates = replicates[np.isfinite(replicates)]
    if not len(replicates):
        return np.nan, np.nan, np.nan
    low, high = np.quantile(replicates, [(1 - level) / 2, (1 + level) / 2])
    return float(low), float(high), float((replicates >= 0).mean())


# ------------------------------------------------------------------ comparisons


def _point_metrics(member: np.ndarray, nonmember: np.ndarray, fpr: float, min_group: int):
    if len(member) < min_group or len(nonmember) < min_group:
        return np.nan, np.nan
    labels = np.r_[np.ones(len(member), bool), np.zeros(len(nonmember), bool)]
    scores = np.r_[member, nonmember]
    auc = float(roc_auc_score(labels, scores))
    # The 1%-FPR threshold needs at least 1/fpr non-members to mean anything.
    tpr = tpr_at_fpr(scores, labels, fpr) if len(nonmember) >= math.ceil(1 / fpr) else np.nan
    return auc, tpr


def _compared_variants(scores: Scores, comparisons) -> set[str]:
    return {v for _, a, b in comparisons if a in scores and b in scores for v in (a, b)}


def analyze_setting(
    seeds: list[SeedCells],
    cell_names: tuple[str, ...],
    comparisons=MI_COMPARISONS,
    n_boot: int = 1000,
    rng: np.random.Generator | None = None,
    fpr: float = 0.01,
    min_group: int = MIN_GROUP,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-seed attack metrics and paired comparisons for one (dataset, n).

    Returns (`per_seed`: one row per seed x cell x variant with `auc`, `tpr_at_fpr`,
    `members`, `nonmembers`; `paired`: see `paired_differences`).
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    rows, draws = [], {}
    for seed_cells in seeds:
        for cell, scores in seed_cells.cells.items():
            key = dict(zip(cell_names, cell))
            for variant, (member, nonmember) in scores.items():
                auc, tpr = _point_metrics(member, nonmember, fpr, min_group)
                rows.append({**key, "seed": seed_cells.seed, "variant": variant, "auc": auc,
                             "tpr_at_fpr": tpr, "members": len(member),
                             "nonmembers": len(nonmember)})
            compared = _compared_variants(scores, comparisons)
            n1, n0 = (len(a) for a in next(iter(scores.values())))
            if n_boot and compared and n1 >= min_group and n0 >= min_group:
                draws[(seed_cells.seed, cell)] = bootstrap_auc_draws(
                    {v: scores[v] for v in compared}, n_boot, rng
                )
    per_seed = pd.DataFrame(rows)
    if per_seed.empty:
        return per_seed, pd.DataFrame()
    paired = paired_differences(per_seed, list(cell_names), comparisons, draws, rng)
    return per_seed, paired


def paired_differences(
    per_seed: pd.DataFrame,
    by: list[str],
    comparisons=MI_COMPARISONS,
    draws: dict | None = None,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """Paired a - b per group of `by`, over the `seed` column, for `auc` and `tpr_at_fpr`.

    `draws[(seed, cell)][variant]` (from `analyze_setting`) adds the hierarchical
    bootstrap interval for AUC; `cell` is the tuple of the group's `by` values.
    """
    rng = rng if rng is not None else np.random.default_rng(0)
    rows = []
    for metric in ("auc", "tpr_at_fpr"):
        wide = per_seed.pivot_table(index=by + ["seed"], columns="variant", values=metric,
                                    aggfunc="first", dropna=False)
        for keys, group in wide.groupby(level=by, sort=False):
            keys = keys if isinstance(keys, tuple) else (keys,)
            for name, a, b in comparisons:
                if a not in group or b not in group:
                    continue
                pair = group[[a, b]].dropna()
                if pair.empty:
                    continue
                diff = (pair[a] - pair[b]).to_numpy()
                mean, half = mean_ci(diff)
                p = (stats.wilcoxon(diff).pvalue
                     if len(diff) > 1 and np.any(diff != 0) else np.nan)
                row = {**dict(zip(by, keys)), "comparison": name, "a": a, "b": b,
                       "metric": metric, "mean_diff": mean, "ci95_low": mean - half,
                       "ci95_high": mean + half, "n_seeds": len(diff),
                       "a_lower": int((diff < 0).sum()), "wilcoxon_p": p,
                       "mean_a": float(pair[a].mean()), "mean_b": float(pair[b].mean())}
                if metric == "auc" and draws:
                    seeds = pair.index.get_level_values("seed")
                    diffs = [draws[(s, keys)][a] - draws[(s, keys)][b]
                             for s in seeds if (s, keys) in draws]
                    if diffs:
                        low, high, ge0 = hierarchical_interval(diffs, rng)
                        row.update(boot_ci95_low=low, boot_ci95_high=high, boot_frac_ge0=ge0)
                rows.append(row)
    return pd.DataFrame(rows)


def pooled_differences(
    per_seed: pd.DataFrame, cell_names: tuple[str, ...], comparisons=MI_COMPARISONS
) -> pd.DataFrame:
    """Paired differences pooled over every (dataset, n) per n (`dataset == "ALL"`) and
    over everything (`dataset == n == "ALL"`); each (dataset, n, seed) counts once.
    `per_seed` needs `dataset`, `n` and `seed` columns."""
    unit = per_seed.assign(
        n=per_seed["n"].astype(str),
        seed=per_seed["dataset"] + "/" + per_seed["n"].astype(str) + "/"
        + per_seed["seed"].astype(str),
    )
    by = ["dataset", "n", *cell_names]
    per_n = paired_differences(unit.assign(dataset="ALL"), by, comparisons)
    overall = paired_differences(unit.assign(dataset="ALL", n="ALL"), by, comparisons)
    return pd.concat([per_n, overall], ignore_index=True)


def sort_table(df: pd.DataFrame) -> pd.DataFrame:
    """Order rows by comparison (MI_COMPARISONS order), dataset, n and bucket."""
    if df.empty:
        return df
    names = [name for name, _, _ in MI_COMPARISONS]
    buckets = ["all", *SUPPORT_BUCKETS]

    def key(col: pd.Series) -> pd.Series:
        if col.name == "comparison":
            return col.map(lambda v: names.index(v) if v in names else len(names))
        if col.name == "dataset":
            return col.map(lambda v: (v == "ALL", v))
        if col.name == "n":
            return col.map(lambda v: np.inf if v == "ALL" else n_sort_key(str(v)))
        if col.name == "bucket":
            return col.map(buckets.index)
        return col

    cols = [c for c in ("metric", "comparison", "dataset", "n", "targets", "subset", "bucket")
            if c in df]
    return df.sort_values(cols, key=key).reset_index(drop=True)


# ------------------------------------------------------------- loss-based MI


def loss_mi_cells(
    member_nll: dict[str, np.ndarray],
    nonmember_nll: dict[str, np.ndarray],
    member_bucket: np.ndarray,
    nonmember_bucket: np.ndarray,
    member_unique: np.ndarray,
    nonmember_unique: np.ndarray,
) -> dict[tuple[str, str], Scores]:
    """Row NLLs [n_train] / [n_test] per variant -> cells keyed (subset, bucket) with
    scores -NLL.

    `subset` is "all" or "unique" (rows with no other identical training row; the same
    rule for members and non-members, as for DOMIAS). `bucket` is "all" or the fixed
    support bucket of the row's min_j s_{j,1} (members leave-one-out).
    """
    everyone_m = np.ones(len(member_bucket), bool)
    everyone_n = np.ones(len(nonmember_bucket), bool)
    cells: dict[tuple[str, str], Scores] = {}
    for subset, (keep_m, keep_n) in {"all": (everyone_m, everyone_n),
                                     "unique": (member_unique, nonmember_unique)}.items():
        for i, bucket in enumerate(["all", *SUPPORT_BUCKETS]):
            sel_m = keep_m if bucket == "all" else keep_m & (member_bucket == i - 1)
            sel_n = keep_n if bucket == "all" else keep_n & (nonmember_bucket == i - 1)
            cells[(subset, bucket)] = {
                v: (-member_nll[v][sel_m], -nonmember_nll[v][sel_n]) for v in member_nll
            }
    return cells


def find_settings(results: Path, stages: list[str], marker: str) -> list[tuple[str, str]]:
    """(dataset, n_tag) pairs with at least one `<stage>/<dataset>/n<n>/*/seed*/<marker>`."""
    found = {
        (path.parents[3].name, path.parents[2].name.removeprefix("n"))
        for stage in stages
        for path in Path(results, stage).glob(f"*/n*/*/seed*/{marker}")
    }
    return sorted(found, key=lambda s: (s[0], n_sort_key(s[1])))


def find_seeds(results: Path, stages: list[str], dataset: str, n_tag: str, marker: str) -> list[int]:
    return sorted({
        int(path.parent.name.removeprefix("seed"))
        for stage in stages
        for path in Path(results, stage, dataset, f"n{n_tag}").glob(f"*/seed*/{marker}")
    })


def load_loss_mi_seed(
    results: Path, stages: list[str], dataset: str, n_tag: str, seed: int,
    skipped: list[str] | None = None,
) -> SeedCells | None:
    """Loss-based MI cells of one (dataset, n, seed) from saved per-column NLLs.

    Variants are collected from `stages` in order (the first stage holding a variant
    wins). The `bn` run defines the split config and the support buckets; without it the
    seed is skipped. SCSA-family runs not evaluated with raw support are skipped, because
    their training-row NLL understates loss-based MI (PLAN.md Phase 3 protocol fix).
    """
    from tabstruct.data.splits import make_splits
    from tabstruct.eval.support_analysis import bn_support
    from tabstruct.structure.graphs import Graph

    skipped = skipped if skipped is not None else []
    runs: dict[str, Path] = {}
    for stage in stages:
        for run in sorted(Path(results, stage, dataset, f"n{n_tag}").glob(f"*/seed{seed}")):
            needed = ("metrics.json", "per_column_nll.npy", "train_per_column_nll.npy")
            if run.parent.name in runs or not all((run / f).exists() for f in needed):
                continue
            metrics = json.loads((run / "metrics.json").read_text())
            if run.parent.name.startswith("scsa") and metrics.get("scsa_eval_support") != "raw":
                skipped.append(f"{run}: scsa_eval_support={metrics.get('scsa_eval_support')!r}, "
                               "not 'raw' (pre-2026-11-28 run)")
                continue
            runs[run.parent.name] = run
    if "bn" not in runs:
        skipped.append(f"{dataset} n{n_tag} seed{seed}: no bn run with NLL arrays")
        return None

    cfg = yaml.safe_load((runs["bn"] / "config.yaml").read_text())
    splits = make_splits(dataset, None if n_tag == "full" else int(n_tag), seed, cfg)
    train, test = splits.train.to_numpy(), splits.test.to_numpy()
    bn = Graph.from_dict(json.loads((runs["bn"] / "graph.json").read_text()))
    s_train, s_test = bn_support(train, test, bn)

    targets = pd.concat([splits.train, splits.test], ignore_index=True)
    labels = np.r_[np.ones(len(train), bool), np.zeros(len(test), bool)]
    unique = loo_duplicate_counts(splits.train, targets, labels) == 0

    member_nll, nonmember_nll = {}, {}
    for variant, run in runs.items():
        test_nll, train_nll = np.load(run / "per_column_nll.npy"), np.load(run / "train_per_column_nll.npy")
        if test_nll.shape != test.shape or train_nll.shape != train.shape:
            raise ValueError(f"{run}: NLL arrays {train_nll.shape}/{test_nll.shape} do not match "
                             f"train {train.shape} / test {test.shape}")
        member_nll[variant], nonmember_nll[variant] = train_nll.sum(1), test_nll.sum(1)
    cells = loss_mi_cells(member_nll, nonmember_nll,
                          bucket_index(s_train.min(1)), bucket_index(s_test.min(1)),
                          unique[: len(train)], unique[len(train):])
    return SeedCells(seed, cells)


# --------------------------------------------------------------------- DOMIAS


def load_domias_seed(seed: int, runs: dict[str, Path]) -> SeedCells:
    """DOMIAS cells keyed (targets, subset) from each run's `domias_scores.json`.

    Targets depend only on (train, test, seed), so every variant of a seed must report the
    same member labels and duplicate counts; a mismatch raises instead of silently
    pairing different rows. `subset` "unique" keeps targets with no other identical
    training row, as `privacy.unique_subset_auc` does.
    """
    reference: dict[str, tuple[np.ndarray, np.ndarray, Path]] = {}
    cells: dict[tuple[str, str], Scores] = {}
    for variant, run in runs.items():
        data = json.loads((run / "domias_scores.json").read_text())
        for mode, arrays in data.items():
            labels = np.asarray(arrays["is_member"], dtype=bool)
            dup = np.asarray(arrays["loo_duplicates"], dtype=np.int64)
            scores = np.asarray(arrays["scores"], dtype=float)
            if mode in reference:
                ref_labels, ref_dup, ref_run = reference[mode]
                if not (np.array_equal(labels, ref_labels) and np.array_equal(dup, ref_dup)):
                    raise ValueError(f"{run}: {mode} targets differ from {ref_run}")
            else:
                reference[mode] = (labels, dup, run)
            for subset, keep in (("all", np.ones_like(labels)), ("unique", dup == 0)):
                cells.setdefault((mode, subset), {})[variant] = (
                    scores[keep & labels], scores[keep & ~labels]
                )
    return SeedCells(seed, cells)


def load_domias_setting(results: Path, stage: str, dataset: str, n_tag: str,
                        seeds: list[int] | None = None) -> list[SeedCells]:
    """Every seed of `<stage>/<dataset>/n<n>` with DOMIAS score files."""
    out = []
    for seed in find_seeds(results, [stage], dataset, n_tag, "domias_scores.json"):
        if seeds is not None and seed not in seeds:
            continue
        runs = {
            run.parent.name: run
            for run in sorted(Path(results, stage, dataset, f"n{n_tag}").glob(f"*/seed{seed}"))
            if (run / "domias_scores.json").exists()
        }
        out.append(load_domias_seed(seed, runs))
    return out
