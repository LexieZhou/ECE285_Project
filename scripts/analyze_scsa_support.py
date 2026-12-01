"""Compare SCSA with full-prefix NLL on the same test cells by BN-parent support.

Reads saved Stage 1 full-prefix and Stage 3 SCSA outputs. For each (dataset, n, seed),
it rebuilds the fixed split, buckets test cells by support under the Stage 1 learned BN,
and computes the paired per-seed mean NLL difference (SCSA - full-prefix). It also
aggregates the standard SCSA gate weights logged for those BN-support buckets.

Example:
    python scripts/analyze_scsa_support.py --results results --datasets adult child insurance alarm --n 500 5000
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

from tabstruct.data.splits import make_splits
from tabstruct.eval.nll import SUPPORT_BUCKETS, bucket_index
from tabstruct.eval.support_analysis import bn_support, to_original_order
from tabstruct.structure.graphs import Graph


def ci95(values: list[float]) -> tuple[float, float, float]:
    values_array = np.asarray(values, dtype=float)
    values_array = values_array[np.isfinite(values_array)]
    if not len(values_array):
        return np.nan, np.nan, np.nan
    mean = float(values_array.mean())
    if len(values_array) < 2:
        return mean, np.nan, np.nan
    half = float(stats.t.ppf(0.975, len(values_array) - 1)
                 * values_array.std(ddof=1) / np.sqrt(len(values_array)))
    return mean, mean - half, mean + half


def load_nll(run_dir: Path, test_shape: tuple[int, int]) -> np.ndarray:
    graph = Graph.from_dict(json.loads((run_dir / "graph.json").read_text()))
    values = to_original_order(np.load(run_dir / "per_column_nll.npy"), graph.order)
    if values.shape != test_shape:
        raise ValueError(f"{run_dir}: NLL shape {values.shape} does not match test {test_shape}")
    return values


def analyze_group(root: Path, dataset: str, n_tag: str, seed: int) -> list[dict[str, object]]:
    bn_dir = root / "stage1" / dataset / f"n{n_tag}" / "bn" / f"seed{seed}"
    full_dir = root / "stage1" / dataset / f"n{n_tag}" / "full_prefix" / f"seed{seed}"
    scsa_dir = root / "stage3" / dataset / f"n{n_tag}" / "scsa" / f"seed{seed}"
    needed = [bn_dir, full_dir, scsa_dir]
    if any(not (path / "metrics.json").exists() for path in needed):
        return []

    cfg = yaml.safe_load((scsa_dir / "config.yaml").read_text())
    n = None if n_tag == "full" else int(n_tag)
    splits = make_splits(dataset, n, seed, cfg)
    bn_graph = Graph.from_dict(json.loads((bn_dir / "graph.json").read_text()))
    _, support_test = bn_support(
        splits.train.to_numpy(), splits.test.to_numpy(), bn_graph
    )
    test_shape = splits.test.shape
    full_nll = load_nll(full_dir, test_shape)
    scsa_nll = load_nll(scsa_dir, test_shape)
    cell_bucket = bucket_index(support_test.ravel())

    metrics = json.loads((scsa_dir / "metrics.json").read_text())
    gate_buckets = metrics.get("scsa_gate_by_support", {}).get("test", {}).get("bn", {})
    if not gate_buckets:
        raise ValueError(f"{scsa_dir}: missing scsa_gate_by_support.test.bn")

    rows = []
    for bucket_idx, bucket_name in enumerate(SUPPORT_BUCKETS):
        keep = cell_bucket == bucket_idx
        count = int(keep.sum())
        if not count:
            continue
        full_mean = float(full_nll.ravel()[keep].mean())
        scsa_mean = float(scsa_nll.ravel()[keep].mean())
        gate = gate_buckets[bucket_name]
        if gate.get("cells") is not None and int(gate["cells"]) != count:
            raise ValueError(
                f"{scsa_dir}: {bucket_name} support count differs from logged gate "
                f"count ({count} vs {gate['cells']})"
            )
        gate_mean = gate.get("mean") or {}
        rows.append({
            "dataset": dataset,
            "n": n_tag,
            "seed": seed,
            "bucket": bucket_name,
            "cells": count,
            "full_prefix_nll": full_mean,
            "scsa_nll": scsa_mean,
            "delta_scsa_minus_full_prefix": scsa_mean - full_mean,
            "gate_cells": gate.get("cells"),
            "gate_bn_weight": gate_mean.get("bn"),
            "gate_full_prefix_weight": gate_mean.get("full_prefix"),
            "gate_marginal_weight": gate_mean.get("marginal"),
        })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="reports/tables/scsa_support_comparison.csv")
    parser.add_argument("--datasets", nargs="+", default=["adult", "child", "insurance", "alarm"])
    parser.add_argument("--n", nargs="+", default=["500", "5000"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    root = Path(args.results)
    paired_rows = []
    missing = []
    for dataset in args.datasets:
        for n_tag in args.n:
            for seed in args.seeds:
                group_rows = analyze_group(root, dataset, n_tag, seed)
                if not group_rows:
                    missing.append((dataset, n_tag, seed))
                paired_rows.extend(group_rows)
    if not paired_rows:
        raise SystemExit("No paired SCSA/full-prefix run groups found")

    per_seed = pd.DataFrame(paired_rows)
    output_rows = []
    keys = ["dataset", "n", "bucket"]
    for key, group in per_seed.groupby(keys, sort=False):
        dataset, n_tag, bucket = key
        delta, low, high = ci95(group["delta_scsa_minus_full_prefix"].tolist())
        gate = {}
        for name in ("bn", "full_prefix", "marginal"):
            vals = group[f"gate_{name}_weight"].dropna().astype(float).tolist()
            gate[name] = float(np.mean(vals)) if vals else np.nan
        output_rows.append({
            "dataset": dataset,
            "n": n_tag,
            "bucket": bucket,
            "n_paired_seeds": int(group["seed"].nunique()),
            "mean_cells_per_seed": float(group["cells"].mean()),
            "min_cells_per_seed": int(group["cells"].min()),
            "max_cells_per_seed": int(group["cells"].max()),
            "full_prefix_nll": float(group["full_prefix_nll"].mean()),
            "scsa_nll": float(group["scsa_nll"].mean()),
            "delta_scsa_minus_full_prefix": delta,
            "delta_ci95_low": low,
            "delta_ci95_high": high,
            "gate_bn_weight": gate["bn"],
            "gate_full_prefix_weight": gate["full_prefix"],
            "gate_marginal_weight": gate["marginal"],
        })

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(output_rows).to_csv(out, index=False)
    print(f"wrote {len(output_rows)} dataset/size/bucket summaries to {out}")
    print(f"paired run groups: {len(per_seed[['dataset', 'n', 'seed']].drop_duplicates())}")
    if missing:
        print(f"missing/unpaired groups ({len(missing)}): {missing}")


if __name__ == "__main__":
    main()
