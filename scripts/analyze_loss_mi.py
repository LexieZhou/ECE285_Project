"""Paired loss-based membership inference (white box) across saved generators.

Members are all training rows and non-members all test rows of a (dataset, n, seed),
scored by -NLL of the row under the released model (`train_per_column_nll.npy` /
`per_column_nll.npy`; no retraining). Cells: subset {all, unique} x bucket {all, zero,
low, medium, high}, where the bucket is the row's min_j s_{j,1} under the learned BN
(members leave-one-out, as in Stage 2). Variants are compared by paired per-seed AUC
differences (see `tabstruct.eval.paired_mi`); negative = the first variant leaks less.

Example (on DataHub, where results/stage1 and results/stage3 live):
    python scripts/analyze_loss_mi.py --results results --stages stage1 stage3 --n 500 5000

Writes:
    <out>/per_seed.csv       one row per (dataset, n, seed, subset, bucket, variant)
    <out>/skipped.txt        runs or seeds left out, and why
    <table>                  paired comparisons per (dataset, n) plus pooled "ALL" rows
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tabstruct.eval.paired_mi import (
    LOSS_CELLS,
    analyze_setting,
    find_seeds,
    find_settings,
    load_loss_mi_seed,
    pooled_differences,
    sort_table,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default="results")
    parser.add_argument("--stages", nargs="+", default=["stage1", "stage3"],
                        help="source stages, searched in order (stage1 must hold the bn run)")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--n", nargs="+", dest="ns", help="e.g. 500 5000 full")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--n-boot", type=int, default=1000,
                        help="within-seed bootstrap draws for the AUC interval (0 = skip)")
    parser.add_argument("--boot-seed", type=int, default=20261201)
    parser.add_argument("--fpr", type=float, default=0.01)
    parser.add_argument("--out", default="results/analysis/loss_mi")
    parser.add_argument("--table", default="reports/tables/loss_mi_paired.csv")
    args = parser.parse_args()

    results, out = Path(args.results), Path(args.out)
    rng = np.random.default_rng(args.boot_seed)
    skipped: list[str] = []
    per_seed_all, paired_all = [], []
    for dataset, n_tag in find_settings(results, args.stages, "train_per_column_nll.npy"):
        if (args.datasets and dataset not in args.datasets) or (args.ns and n_tag not in args.ns):
            continue
        seeds = []
        for seed in find_seeds(results, args.stages, dataset, n_tag, "train_per_column_nll.npy"):
            if args.seeds is not None and seed not in args.seeds:
                continue
            loaded = load_loss_mi_seed(results, args.stages, dataset, n_tag, seed, skipped)
            if loaded is not None:
                seeds.append(loaded)
        if not seeds:
            continue
        print(f"{dataset} n={n_tag}: {len(seeds)} seeds", flush=True)
        per_seed, paired = analyze_setting(seeds, LOSS_CELLS, n_boot=args.n_boot, rng=rng,
                                           fpr=args.fpr)
        per_seed_all.append(per_seed.assign(dataset=dataset, n=n_tag))
        paired_all.append(paired.assign(dataset=dataset, n=n_tag))

    if not per_seed_all:
        raise SystemExit(f"no runs with train_per_column_nll.npy found under {results} "
                         f"for stages {args.stages}")
    per_seed = pd.concat(per_seed_all, ignore_index=True)
    paired = pd.concat(paired_all + [pooled_differences(per_seed, LOSS_CELLS)], ignore_index=True)
    lead = ["metric", "comparison", "dataset", "n", *LOSS_CELLS]
    paired = sort_table(paired[lead + [c for c in paired.columns if c not in lead]])

    out.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(out / "per_seed.csv", index=False)
    (out / "skipped.txt").write_text("".join(f"{line}\n" for line in skipped))
    Path(args.table).parent.mkdir(parents=True, exist_ok=True)
    paired.to_csv(args.table, index=False)

    headline = paired[(paired["metric"] == "auc") & (paired["subset"] == "all")
                      & (paired["bucket"] == "all")
                      & paired["comparison"].isin(["scsa - full_prefix", "bn - full_prefix",
                                                   "scsa - scsa_const_gate"])]
    cols = ["comparison", "dataset", "n", "mean_a", "mean_b", "mean_diff", "ci95_low",
            "ci95_high", "a_lower", "n_seeds"]
    print("\nLoss-based MI AUC, all rows (negative mean_diff = first variant leaks less):")
    print(headline[cols].round(4).to_string(index=False))
    print(f"\n{len(skipped)} skipped (see {out / 'skipped.txt'})")
    print(f"wrote {out / 'per_seed.csv'} and {args.table}")


if __name__ == "__main__":
    main()
