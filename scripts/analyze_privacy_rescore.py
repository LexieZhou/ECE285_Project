"""P2: paired comparisons for the rescored black-box attacks and the P2-B sweep.

Reads `results/privacy_rescore/<attack>/...` (from `rescore_privacy.py`) and, for loss-based
MI, the Stage 1 / Stage 3 / stage_b NLL arrays. Uses `paired_mi` unchanged, with the
Stage 4 comparisons plus, for every P2-B variant v: v - full_prefix, v - bn_val and
v - bn_val_cpt.

Writes:
    reports/tables/p2_privacy_paired.csv    paired comparisons, column `attack`
                                            (domias_bn, domias_kde, dcr, loss)
    reports/tables/p2_frontier.csv          per (dataset, n, variant): mean test NLL,
                                            TVD, TSTR and mean AUC per attack x targets
    results/analysis/p2/per_seed.csv        per-seed AUCs

Example:
    python scripts/analyze_privacy_rescore.py
    python scripts/analyze_privacy_rescore.py --rescore results/privacy_rescore_p4 \
        --metrics-stages stage5 --utility-stage stage4_p4 --no-loss \
        --table reports/tables/p4_privacy_paired.csv \
        --frontier reports/tables/p4_frontier.csv --out results/analysis/p4      # P4
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from tabstruct.eval.paired_mi import (
    DOMIAS_CELLS,
    LOSS_CELLS,
    MI_COMPARISONS,
    analyze_setting,
    find_settings,
    load_domias_setting,
    load_loss_mi_seed,
    pooled_differences,
    sort_table,
)

ATTACKS = ("domias_bn", "domias_kde", "dcr")
EXTRA = [
    ("bn_cpt - full_prefix", "bn_cpt", "full_prefix"),
    ("bn_val_cpt - full_prefix", "bn_val_cpt", "full_prefix"),
    ("bn_val_cpt - bn_val", "bn_val_cpt", "bn_val"),
    ("bn_cpt - bn", "bn_cpt", "bn"),
]


def comparisons(variants: set[str]) -> list[tuple[str, str, str]]:
    out = list(MI_COMPARISONS) + EXTRA
    for v in sorted(x for x in variants if x.startswith("bnval_")):
        out += [(f"{v} - {b}", v, b) for b in ("full_prefix", "bn_val", "bn_val_cpt")]
    return out


DEFAULT_METRICS_STAGES = ("stage_b", "stage1", "stage3", "stage4")


def run_metrics(
    results: Path, dataset: str, n: str, variant: str, seed: int,
    stages: tuple[str, ...] = DEFAULT_METRICS_STAGES, utility_stage: str = "stage4",
) -> dict | None:
    """The run's metrics from the first of `stages` that has it; for a neural or counting
    source run, merged with the TVD / TSTR metrics of its `utility_stage` evaluation."""
    for stage in stages:
        path = results / stage / dataset / f"n{n}" / variant / f"seed{seed}" / "metrics.json"
        if path.exists():
            data = json.loads(path.read_text())
            if stage != utility_stage and stage != "stage_b":
                s4 = results / utility_stage / dataset / f"n{n}" / variant / f"seed{seed}" / "metrics.json"
                if s4.exists():  # utility metrics of neural / counting sources live in Stage 4
                    data = {**json.loads(s4.read_text()), **{k: v for k, v in data.items()
                                                               if k.startswith("nll_")}}
            return data
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default="results")
    parser.add_argument("--rescore", default="results/privacy_rescore")
    parser.add_argument("--n-boot", type=int, default=0,
                        help="hierarchical bootstrap draws (0 = t-intervals only)")
    parser.add_argument("--no-loss", action="store_true")
    parser.add_argument("--table", default="reports/tables/p2_privacy_paired.csv")
    parser.add_argument("--frontier", default="reports/tables/p2_frontier.csv")
    parser.add_argument("--out", default="results/analysis/p2")
    parser.add_argument("--metrics-stages", nargs="+", default=list(DEFAULT_METRICS_STAGES),
                        help="stages searched in order for each variant's metrics (frontier)")
    parser.add_argument("--utility-stage", default="stage4",
                        help="stage holding the TVD / TSTR evaluation of saved samples")
    args = parser.parse_args()
    results, rescore = Path(args.results), Path(args.rescore)
    rng = np.random.default_rng(20261202)

    variants = {p.name for a in ATTACKS for p in (rescore / a).glob("*/n*/*")}
    comps = comparisons(variants)
    per_seed_all, paired_all = [], []
    for attack in ATTACKS:
        for dataset, n_tag in find_settings(rescore, [attack], "domias_scores.json"):
            seeds = load_domias_setting(rescore, attack, dataset, n_tag)
            per_seed, paired = analyze_setting(seeds, DOMIAS_CELLS, comparisons=comps,
                                               n_boot=args.n_boot, rng=rng)
            per_seed_all.append(per_seed.assign(attack=attack, dataset=dataset, n=n_tag))
            paired_all.append(paired.assign(attack=attack, dataset=dataset, n=n_tag))
        print(f"{attack}: done", flush=True)
    if not args.no_loss:
        stages = ["stage1", "stage3", "stage_b"]
        for dataset, n_tag in find_settings(results, ["stage_b"], "metrics.json"):
            seeds = [s for s in (load_loss_mi_seed(results, stages, dataset, n_tag, seed)
                                 for seed in range(5)) if s is not None]
            # Bucket "all" only (subsets all / unique), and only the variants that were
            # rescored: this drops the teammate-environment ablations in results/stage3.
            cells = [type(s)(s.seed, {k: {v: x for v, x in scores.items() if v in variants}
                                      for k, scores in s.cells.items() if k[1] == "all"})
                     for s in seeds]
            per_seed, paired = analyze_setting(cells, LOSS_CELLS, comparisons=comps,
                                               n_boot=args.n_boot, rng=rng)
            per_seed_all.append(per_seed.assign(attack="loss", dataset=dataset, n=n_tag))
            paired_all.append(paired.assign(attack="loss", dataset=dataset, n=n_tag))
            print(f"loss {dataset} n={n_tag}: done", flush=True)

    per_seed = pd.concat(per_seed_all, ignore_index=True)
    pooled = []
    for attack, group in per_seed.groupby("attack"):
        cells = LOSS_CELLS if attack == "loss" else DOMIAS_CELLS
        pooled.append(pooled_differences(group.drop(columns="attack"), cells, comps)
                      .assign(attack=attack))
    paired = pd.concat(paired_all + pooled, ignore_index=True)
    lead = ["attack", "metric", "comparison", "dataset", "n", "targets", "subset", "bucket"]
    paired = paired[[c for c in lead if c in paired] + [c for c in paired if c not in lead]]
    # Black-box rows have no `bucket`, loss rows no `targets`: drop each group's empty
    # columns so `sort_table` only sorts by columns that exist for that attack.
    paired = pd.concat([sort_table(g.dropna(axis=1, how="all"))
                        for _, g in paired.groupby("attack", sort=False)], ignore_index=True)
    paired = paired[[c for c in lead if c in paired] + [c for c in paired if c not in lead]]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(out / "per_seed.csv", index=False)
    Path(args.table).parent.mkdir(parents=True, exist_ok=True)
    paired.to_csv(args.table, index=False)

    # Frontier: utility next to mean attack AUC (all targets / all rows) per variant.
    auc = per_seed[per_seed["subset"] == "all"].copy()
    auc["cell"] = np.where(auc["attack"] == "loss", "loss",
                           auc["attack"] + "_" + auc["targets"].fillna(""))
    auc = auc.pivot_table(index=["dataset", "n", "variant", "seed"], columns="cell",
                          values="auc", aggfunc="first").reset_index()
    rows = []
    for rec in auc.itertuples(index=False):
        m = run_metrics(results, rec.dataset, rec.n, rec.variant, rec.seed,
                        tuple(args.metrics_stages), args.utility_stage) or {}
        tstr = m.get("tstr") or {}
        rows.append({"nll_test": m.get("nll_test", m.get("source_nll_test")),
                     "nll_val": m.get("nll_val"),
                     "tvd_mean": (m.get("tvd_test") or {}).get("tvd_mean"),
                     "tstr_accuracy": tstr.get("tstr_accuracy"),
                     "selected_alpha": m.get("selected_alpha")})
    full = pd.concat([auc, pd.DataFrame(rows)], axis=1)
    frontier = full.drop(columns="seed").groupby(["dataset", "n", "variant"]).mean(numeric_only=True)
    frontier.insert(0, "n_seeds", full.groupby(["dataset", "n", "variant"]).size())
    frontier.reset_index().to_csv(args.frontier, index=False)
    print(f"wrote {args.table}, {args.frontier}, {out / 'per_seed.csv'}")


if __name__ == "__main__":
    main()
