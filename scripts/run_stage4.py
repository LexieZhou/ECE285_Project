"""Evaluate saved Stage 1/3 samples and fit Stage 4 baselines.

Examples:
    python scripts/run_stage4.py --config configs/stage4.yaml --dry-run
    python scripts/run_stage4.py --config configs/stage4.yaml --datasets adult --n 500 --seeds 0 --dry-run
    python scripts/run_stage4.py --config configs/stage4.yaml --datasets adult --n 500 --seeds 0

Each completed evaluation is saved under results/stage4/.../metrics.json. Results are
written per model run so rerunning after interruption skips completed evaluations.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tabstruct.baselines.smote import SMOTEGenerator
from tabstruct.baselines.tvae import TVAEGenerator
from tabstruct.data.splits import make_splits
from tabstruct.eval.fidelity import tstr, tvd_marginals
from tabstruct.eval.privacy import domias_scores, membership_metrics, select_membership_targets
from tabstruct.utils import load_config, run_dir, save_json


def _source_runs(results: Path, stage: str, dataset: str, n_tag: str, seed: int):
    parent = results / stage / dataset / f"n{n_tag}"
    if not parent.exists():
        return []
    return [
        p for p in sorted(parent.glob(f"*/seed{seed}"))
        if (p / "samples.csv").exists() and (p / "metrics.json").exists()
    ]


def _write_csv_atomic(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _validate_sample(sample: pd.DataFrame, splits) -> pd.DataFrame:
    if list(sample.columns) != splits.columns:
        raise ValueError("synthetic sample columns do not match the split's original column order")
    if len(sample) != len(splits.train):
        raise ValueError(f"expected {len(splits.train)} synthetic rows, found {len(sample)}")
    numeric = sample.apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all() or not np.equal(numeric, np.floor(numeric)).all():
        raise ValueError("synthetic table contains missing, non-finite, or non-integer codes")
    x = numeric.astype(np.int64)
    for j, card in enumerate(splits.cardinalities):
        if np.any((x[:, j] < 0) | (x[:, j] >= card)):
            raise ValueError(f"synthetic samples contain an invalid code in {sample.columns[j]!r}")
    return pd.DataFrame(x, columns=splits.columns)


def _baseline_settings(variant: str, n_train: int, cfg: dict[str, Any]) -> dict[str, Any]:
    """Resolved hyperparameters of a Stage 4 baseline; saved in its metrics.json."""
    settings = cfg["baselines"][variant]
    if variant == "smote":
        return {"k": int(settings.get("k", 5))}
    if variant == "tvae":
        batch_size = int(settings.get("batch_size", 500))
        min_steps = int(settings.get("min_steps_per_epoch", 10))
        return {
            "epochs": int(settings.get("epochs", 300)),
            "batch_size": batch_size,
            "min_steps_per_epoch": min_steps,
            "batch_size_used": TVAEGenerator.effective_batch_size(n_train, batch_size, min_steps),
        }
    raise ValueError(f"unknown Stage 4 baseline {variant!r}")


def _make_baseline_sample(variant: str, splits, cfg: dict[str, Any], seed: int) -> pd.DataFrame:
    settings = _baseline_settings(variant, len(splits.train), cfg)
    if variant == "smote":
        generator = SMOTEGenerator(k=settings["k"])
    else:
        generator = TVAEGenerator(
            epochs=settings["epochs"], seed=seed, batch_size=settings["batch_size"],
            min_steps_per_epoch=settings["min_steps_per_epoch"],
        )
    generator.fit(splits.train, splits.cardinalities)
    return generator.sample(len(splits.train), seed)


def _membership_targets(splits, seed: int, cfg: dict[str, Any]):
    return select_membership_targets(
        splits.train,
        splits.test,
        count=int(cfg["eval"]["n_mi_targets"]),
        seed=seed,
        k=int(cfg["eval"].get("vulnerability_k", 5)),
    )


def _evaluate(
    sample: pd.DataFrame,
    splits,
    cfg: dict[str, Any],
    seed: int,
    privacy_only: bool = False,
) -> dict[str, Any]:
    sample = _validate_sample(sample, splits)
    result: dict[str, Any] = {
        "n_train": len(splits.train),
        "n_test": len(splits.test),
    }
    if not privacy_only:
        target_name = cfg["eval"]["tstr_targets"][cfg["run_dataset"]]
        # Schema class count, so the AUC definition never depends on which classes a
        # generator's samples happen to contain.
        n_classes = splits.cardinalities[splits.columns.index(target_name)]
        result.update({
            "tvd_test": tvd_marginals(splits.test, sample),
            "tstr": tstr(sample, splits.test, target_name, seed=seed, n_classes=n_classes),
            "tstr_real_train_reference": tstr(
                splits.train, splits.test, target_name, seed=seed, n_classes=n_classes
            ),
            "tstr_target": target_name,
        })
    targets, labels = _membership_targets(splits, seed, cfg)
    domias_cfg = cfg["eval"].get("domias", {})
    combined_targets = pd.concat([targets["random"], targets["outlier"]], ignore_index=True)
    all_scores = domias_scores(
        combined_targets, sample, splits.reference,
        cardinalities=splits.cardinalities,
        estimator=domias_cfg.get("estimator", "bn"),
        max_indegree=int(domias_cfg.get("max_indegree", 3)),
        equivalent_sample_size=float(domias_cfg.get("equivalent_sample_size", 1.0)),
    )
    count = len(labels) // 2
    scores = all_scores[: len(targets["random"])]
    result["domias_random"] = {
        **membership_metrics(scores, labels, fpr=float(cfg["eval"].get("fpr", 0.01))),
        "n_members": count,
        "n_nonmembers": count,
        "score_direction": "higher means more likely to be a member",
    }
    outlier_scores = all_scores[len(targets["random"]):]
    result["domias_outlier"] = {
        **membership_metrics(outlier_scores, labels, fpr=float(cfg["eval"].get("fpr", 0.01))),
        "n_members": count,
        "n_nonmembers": count,
        "selection": f"top {count} by k-nearest-neighbor vulnerability (k={cfg['eval'].get('vulnerability_k', 5)})",
        "score_direction": "higher means more likely to be a member",
    }
    result["_domias_score_arrays"] = {
        mode: {"scores": mode_scores.tolist(), "is_member": labels.tolist()}
        for mode, mode_scores in (("random", scores), ("outlier", outlier_scores))
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/stage4.yaml")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--n", nargs="+", dest="ns")
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--variants", nargs="+")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--privacy-only", action="store_true",
                        help="skip TVD/TSTR and compute only DOMIAS for saved generators")
    args = parser.parse_args()

    cfg = load_config(args.config)
    results = Path(cfg["paths"]["results_dir"])
    seeds = args.seeds if args.seeds is not None else cfg["grid"]["seeds"]
    tasks = []
    missing_sources = []
    for dataset, spec in cfg["grid"]["datasets"].items():
        if args.datasets and dataset not in args.datasets:
            continue
        for n in spec["n"]:
            n_tag = str(n)
            if args.ns and n_tag not in args.ns:
                continue
            for seed in seeds:
                for stage in cfg.get("sources", ["stage1", "stage3"]):
                    found = _source_runs(results, stage, dataset, n_tag, seed)
                    expected = list(cfg.get("expected_sources", {}).get(stage, []))
                    if stage == "stage1" and dataset != "adult":
                        expected += cfg.get("expected_sources", {}).get("stage1_bnlearn_extra", [])
                    if args.variants:
                        expected = [name for name in expected if name in args.variants]
                    found_names = {path.parent.name for path in found}
                    for name in expected:
                        if name not in found_names:
                            missing_sources.append(
                                results / stage / dataset / f"n{n_tag}" / name / f"seed{seed}"
                            )
                    for source in found:
                        variant = source.parent.name
                        if args.variants and variant not in args.variants:
                            continue
                        tasks.append((dataset, n, seed, variant, stage, source))
                for variant in cfg.get("baseline_variants", list(cfg.get("baselines", {}))):
                    if args.variants and variant not in args.variants:
                        continue
                    tasks.append((dataset, n, seed, variant, "stage4", None))

    if args.dry_run:
        print(f"{len(tasks)} evaluation/fitting tasks selected")
        if missing_sources:
            print(f"WARNING: {len(missing_sources)} expected source runs are missing:")
            for missing in missing_sources[:30]:
                print(f"  {missing}")
            if len(missing_sources) > 30:
                print(f"  ... and {len(missing_sources) - 30} more")
        for dataset, n, seed, variant, source_stage, source in tasks:
            print(f"{dataset} n={n} {variant} seed={seed} source={source_stage}"
                  + (f" ({source})" if source is not None else " (fit baseline)"))
        return

    if missing_sources:
        print(f"Refusing to start: {len(missing_sources)} expected source runs are missing.")
        for missing in missing_sources[:30]:
            print(f"  {missing}")
        raise SystemExit(2)

    # Fail before any baseline fitting if a configured task target is not a real column.
    if not args.privacy_only:
        for dataset, spec in cfg["grid"]["datasets"].items():
            if args.datasets and dataset not in args.datasets:
                continue
            if not any(not args.ns or str(n) in args.ns for n in spec["n"]):
                continue
            if not any(seed in seeds for seed in cfg["grid"]["seeds"]):
                continue
            check_n = next(n for n in spec["n"] if not args.ns or str(n) in args.ns)
            check_seed = next(seed for seed in seeds if seed in cfg["grid"]["seeds"])
            check_splits = make_splits(dataset, None if check_n == "full" else int(check_n), check_seed, cfg)
            target = cfg["eval"]["tstr_targets"].get(dataset)
            if target not in check_splits.columns:
                raise SystemExit(
                    f"Configured TSTR target {target!r} is not a column for {dataset}; "
                    f"available columns: {check_splits.columns}"
                )

    failures = []
    cached_key = None
    cached_splits = None
    for dataset, n, seed, variant, source_stage, source in tasks:
        output_stage = cfg.get("stage", "stage4")
        out = run_dir(results, output_stage, dataset, None if n == "full" else int(n), variant, seed)
        metric_path = out / "metrics.json"
        if metric_path.exists() and not args.overwrite:
            print(f"[skip] {out}: metrics.json exists", flush=True)
            continue
        try:
            task_cfg = cfg
            if source is not None:
                source_cfg_path = source / "config.yaml"
                if not source_cfg_path.exists():
                    raise FileNotFoundError(f"missing source run config: {source_cfg_path}")
                source_cfg = load_config(source_cfg_path)
                # The same split protocol is required to evaluate saved samples. Fail
                # closed if the source run used different data or discretization settings.
                if source_cfg.get("data") != cfg.get("data"):
                    raise ValueError(f"source split settings differ from Stage 4 config: {source_cfg_path}")
                if source_cfg.get("paths", {}).get("data_dir") != cfg.get("paths", {}).get("data_dir"):
                    raise ValueError(f"source data path differs from Stage 4 config: {source_cfg_path}")
            task_cfg = {**task_cfg, "run_dataset": dataset}
            split_key = (dataset, n, seed)
            if split_key != cached_key:
                cached_splits = make_splits(
                    dataset, None if n == "full" else int(n), seed, cfg
                )
                cached_key = split_key
            splits = cached_splits
            if source is None:
                sample_path = out / "samples.csv"
                if sample_path.exists() and not args.overwrite:
                    sample = pd.read_csv(sample_path)
                else:
                    sample = _make_baseline_sample(variant, splits, cfg, seed)
                    sample = _validate_sample(sample, splits)
                    _write_csv_atomic(sample, sample_path)
                source_metrics: dict[str, Any] = {
                    "source_stage": "new_baseline",
                    "baseline_settings": _baseline_settings(variant, len(splits.train), cfg),
                }
            else:
                sample = pd.read_csv(source / "samples.csv")
                sample = _validate_sample(sample, splits)
                source_metric_path = source / "metrics.json"
                source_metrics = {}
                if source_metric_path.exists():
                    saved = json.loads(source_metric_path.read_text(encoding="utf-8"))
                    source_metrics = {
                        "source_nll_test": saved.get("nll_test"),
                        "source_stage": source_stage,
                    }
            evaluated = _evaluate(sample, splits, task_cfg, seed, privacy_only=args.privacy_only)
            score_arrays = evaluated.pop("_domias_score_arrays")
            save_json(score_arrays, out / "domias_scores.json")
            save_json({
                "stage": output_stage,
                "dataset": dataset,
                "n": "full" if n == "full" else int(n),
                "variant": variant,
                "seed": seed,
                **source_metrics,
                **evaluated,
            }, metric_path)
            (out / "stage4_error.txt").unlink(missing_ok=True)
            print(f"[ok] {out}", flush=True)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            (out / "stage4_error.txt").write_text(message + "\n", encoding="utf-8")
            failures.append((out, message))
            print(f"[FAILED] {out}: {message}", flush=True)

    print(f"{len(tasks) - len(failures)}/{len(tasks)} tasks succeeded or were already complete")
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
