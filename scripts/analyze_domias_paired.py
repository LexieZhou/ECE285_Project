"""Paired DOMIAS comparisons from saved Stage 4 / Stage 3.3 target scores.

Every variant of a (dataset, n, seed) is attacked on the same 100 + 100 targets, so
variants are compared by paired per-seed AUC differences instead of overlapping
independent intervals (see `tabstruct.eval.paired_mi`); negative = the first variant
leaks less. Cells: targets {random, outlier} x subset {all, unique}. Reads only
`domias_scores.json`; nothing is refit.

Examples (on DataHub):
    python scripts/analyze_domias_paired.py --results results --stage stage4
    python scripts/analyze_domias_paired.py --results results --stage stage3_mi   # ablations, all n

Writes:
    <out>/per_seed.csv   one row per (dataset, n, seed, targets, subset, variant)
    <table>              paired comparisons per (dataset, n) plus pooled "ALL" rows
Defaults: <out> = results/analysis/domias_paired_<stage>,
          <table> = reports/tables/domias_paired_<stage>.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from tabstruct.eval.paired_mi import (
    DOMIAS_CELLS,
    analyze_setting,
    find_settings,
    load_domias_setting,
    pooled_differences,
    sort_table,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default="results")
    parser.add_argument("--stage", default="stage4")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--n", nargs="+", dest="ns", help="e.g. 500 5000")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--n-boot", type=int, default=2000,
                        help="within-seed bootstrap draws for the AUC interval (0 = skip)")
    parser.add_argument("--boot-seed", type=int, default=20261201)
    parser.add_argument("--fpr", type=float, default=0.01)
    parser.add_argument("--out")
    parser.add_argument("--table")
    args = parser.parse_args()

    results = Path(args.results)
    out = Path(args.out or f"results/analysis/domias_paired_{args.stage}")
    table = Path(args.table or f"reports/tables/domias_paired_{args.stage}.csv")
    rng = np.random.default_rng(args.boot_seed)
    per_seed_all, paired_all = [], []
    for dataset, n_tag in find_settings(results, [args.stage], "domias_scores.json"):
        if (args.datasets and dataset not in args.datasets) or (args.ns and n_tag not in args.ns):
            continue
        seeds = load_domias_setting(results, args.stage, dataset, n_tag, args.seeds)
        if not seeds:
            continue
        print(f"{dataset} n={n_tag}: {len(seeds)} seeds", flush=True)
        per_seed, paired = analyze_setting(seeds, DOMIAS_CELLS, n_boot=args.n_boot, rng=rng,
                                           fpr=args.fpr)
        per_seed_all.append(per_seed.assign(dataset=dataset, n=n_tag))
        if not paired.empty:
            paired_all.append(paired.assign(dataset=dataset, n=n_tag))

    if not per_seed_all:
        raise SystemExit(f"no domias_scores.json found under {results / args.stage}")
    per_seed = pd.concat(per_seed_all, ignore_index=True)
    paired = pd.concat(paired_all + [pooled_differences(per_seed, DOMIAS_CELLS)],
                       ignore_index=True)
    lead = ["metric", "comparison", "dataset", "n", *DOMIAS_CELLS]
    paired = sort_table(paired[lead + [c for c in paired.columns if c not in lead]])

    out.mkdir(parents=True, exist_ok=True)
    per_seed.to_csv(out / "per_seed.csv", index=False)
    table.parent.mkdir(parents=True, exist_ok=True)
    paired.to_csv(table, index=False)

    headline = paired[(paired["metric"] == "auc") & (paired["subset"] == "all")
                      & paired["comparison"].isin(["scsa - full_prefix", "bn - full_prefix",
                                                   "scsa - scsa_const_gate"])]
    cols = ["comparison", "dataset", "n", "targets", "mean_a", "mean_b", "mean_diff",
            "ci95_low", "ci95_high", "a_lower", "n_seeds"]
    print("\nDOMIAS AUC, all targets (negative mean_diff = first variant leaks less):")
    print(headline[cols].round(4).to_string(index=False))
    print(f"\nwrote {out / 'per_seed.csv'} and {table}")


if __name__ == "__main__":
    main()
