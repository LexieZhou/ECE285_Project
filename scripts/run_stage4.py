"""Evaluate saved Stage 1/3 samples and fit Stage 4 baselines.

Examples:
    python scripts/run_stage4.py --config configs/stage4.yaml --dry-run
    python scripts/run_stage4.py --config configs/stage4.yaml --datasets adult --n 500 --seeds 0 --dry-run
    python scripts/run_stage4.py --config configs/stage4.yaml --datasets adult --n 500 --seeds 0

Each completed evaluation is saved under results/<stage>/.../metrics.json together with
its resolved config.yaml. A run is skipped only if its metrics.json already holds every
metric of the current evaluation mode. Privacy-only results are redone by a full run,
not skipped. The mode is `eval.privacy_only` in the config (`--privacy-only` forces it).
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
from tabstruct.eval.privacy import (
    domias_scores,
    duplicate_rates,
    loo_duplicate_counts,
    membership_metrics,
    select_membership_targets,
    unique_subset_auc,
)
from tabstruct.utils import load_config, run_dir, save_json, save_yaml

PRIVACY_KEYS = ("domias_random", "domias_outlier", "domias_random_unique", "domias_outlier_unique")
FIDELITY_KEYS = ("tvd_test", "tstr", "tstr_real_train_reference", "tstr_target")
REQUIRED_KEYS = {
    "privacy_only": PRIVACY_KEYS,
    "full": PRIVACY_KEYS + FIDELITY_KEYS,
}


def _source_runs(results: Path, stage: str, dataset: str, n_tag: str, seed: int):
    parent = results / stage / dataset / f"n{n_tag}"
    if not parent.exists():
        return []
    return [
        p for p in sorted(parent.glob(f"*/seed{seed}"))
        if (p / "samples.csv").exists() and (p / "metrics.json").exists()
    ]


def _filter_sources(found: list[Path], expected: list[str]) -> tuple[list[Path], list[Path]]:
    """Split source run dirs into (configured, unexpected) by variant name.

    Only variants listed in `expected_sources` are evaluated. Otherwise a stray or
    future source dir (e.g. a Stage 3 `smote`) would be evaluated as well, under the
    same output path as a Stage 4 baseline.
    """
    allowed = set(expected)
    kept = [path for path in found if path.parent.name in allowed]
    unexpected = [path for path in found if path.parent.name not in allowed]
    return kept, unexpected


def _output_conflicts(tasks: list[tuple], results: Path, stage: str) -> list[tuple[Path, list[str]]]:
    """Output dirs that more than one task would write; each with the conflicting sources."""
    owners: dict[Path, list[str]] = {}
    for dataset, n, seed, variant, source_stage, source in tasks:
        out = run_dir(results, stage, dataset, None if n == "full" else int(n), variant, seed,
                      create=False)
        owners.setdefault(out, []).append(str(source) if source is not None else f"{source_stage} baseline fit")
    return [(out, srcs) for out, srcs in owners.items() if len(srcs) > 1]


def _resolve_privacy_only(cfg: dict[str, Any], flag: bool) -> bool:
    """Evaluation mode: the config's `eval.privacy_only`, forced on by `--privacy-only`."""
    privacy_only = bool(flag) or bool(cfg.get("eval", {}).get("privacy_only", False))
    if not privacy_only and "tstr_targets" not in cfg.get("eval", {}):
        raise SystemExit(
            "This config has no eval.tstr_targets, so TSTR cannot be computed. "
            "Set eval.privacy_only: true in the config or pass --privacy-only."
        )
    return privacy_only


def _eval_mode(privacy_only: bool) -> str:
    return "privacy_only" if privacy_only else "full"


def _load_metrics(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _missing_keys(saved: dict[str, Any] | None, mode: str) -> list[str]:
    """Metrics of `mode` absent from a saved metrics.json (all of them if there is none)."""
    if saved is None:
        return list(REQUIRED_KEYS[mode])
    return [key for key in REQUIRED_KEYS[mode] if key not in saved]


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
    fpr = float(cfg["eval"].get("fpr", 0.01))
    scores = all_scores[: len(targets["random"])]
    outlier_scores = all_scores[len(targets["random"]):]
    selection = {
        "random": "uniform random",
        "outlier": f"top {count} by k-nearest-neighbor vulnerability "
                   f"(k={cfg['eval'].get('vulnerability_k', 5)})",
    }
    score_arrays = {}
    for mode, mode_scores in (("random", scores), ("outlier", outlier_scores)):
        # Main metric uses every target. Exact duplicates of training rows are reported
        # separately because no attack can separate them (see PLAN.md Stage 4).
        loo_dup = loo_duplicate_counts(splits.train, targets[mode], labels)
        result[f"domias_{mode}"] = {
            **membership_metrics(mode_scores, labels, fpr=fpr),
            "n_members": count,
            "n_nonmembers": count,
            **duplicate_rates(loo_dup, labels),
            "selection": selection[mode],
            "score_direction": "higher means more likely to be a member",
        }
        result[f"domias_{mode}_unique"] = unique_subset_auc(mode_scores, labels, loo_dup)
        score_arrays[mode] = {
            "scores": mode_scores.tolist(),
            "is_member": labels.tolist(),
            "loo_duplicates": loo_dup.tolist(),
        }
    result["_domias_score_arrays"] = score_arrays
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
                        help="skip TVD/TSTR and compute only DOMIAS "
                             "(default: the config's eval.privacy_only)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    privacy_only = _resolve_privacy_only(cfg, args.privacy_only)
    mode = _eval_mode(privacy_only)
    output_stage = cfg.get("stage", "stage4")
    results = Path(cfg["paths"]["results_dir"])
    seeds = args.seeds if args.seeds is not None else cfg["grid"]["seeds"]
    tasks = []
    missing_sources = []
    unexpected_sources = []
    for dataset, spec in cfg["grid"]["datasets"].items():
        if args.datasets and dataset not in args.datasets:
            continue
        for n in spec["n"]:
            n_tag = str(n)
            if args.ns and n_tag not in args.ns:
                continue
            for seed in seeds:
                for stage in cfg.get("sources", ["stage1", "stage3"]):
                    expected = list(cfg.get("expected_sources", {}).get(stage, []))
                    if stage == "stage1" and dataset != "adult":
                        expected += cfg.get("expected_sources", {}).get("stage1_bnlearn_extra", [])
                    found, unexpected = _filter_sources(
                        _source_runs(results, stage, dataset, n_tag, seed), expected
                    )
                    unexpected_sources.extend(unexpected)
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

    if unexpected_sources:
        print(f"WARNING: ignoring {len(unexpected_sources)} source runs whose variant is not "
              "listed in expected_sources:")
        for path in unexpected_sources[:30]:
            print(f"  {path}")
        if len(unexpected_sources) > 30:
            print(f"  ... and {len(unexpected_sources) - 30} more")

    conflicts = _output_conflicts(tasks, results, output_stage)
    if conflicts:
        print(f"Refusing to start: {len(conflicts)} output dirs would be written by more than one task.")
        for out, sources in conflicts[:30]:
            print(f"  {out}: " + "; ".join(sources))
        raise SystemExit(2)

    if args.dry_run:
        print(f"{len(tasks)} evaluation/fitting tasks selected (mode: {mode})")
        if missing_sources:
            print(f"WARNING: {len(missing_sources)} expected source runs are missing:")
            for missing in missing_sources[:30]:
                print(f"  {missing}")
            if len(missing_sources) > 30:
                print(f"  ... and {len(missing_sources) - 30} more")
        for dataset, n, seed, variant, source_stage, source in tasks:
            out = run_dir(results, output_stage, dataset, None if n == "full" else int(n),
                          variant, seed, create=False)
            missing = _missing_keys(_load_metrics(out / "metrics.json"), mode)
            status = ("todo" if len(missing) == len(REQUIRED_KEYS[mode])
                      else "redo" if missing else "done")
            if args.overwrite:
                status = "todo"
            print(f"[{status}] {dataset} n={n} {variant} seed={seed} source={source_stage}"
                  + (f" ({source})" if source is not None else " (fit baseline)"))
        return

    if missing_sources:
        print(f"Refusing to start: {len(missing_sources)} expected source runs are missing.")
        for missing in missing_sources[:30]:
            print(f"  {missing}")
        raise SystemExit(2)

    # Fail before any baseline fitting if a configured task target is not a real column.
    if not privacy_only:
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
        out = run_dir(results, output_stage, dataset, None if n == "full" else int(n), variant, seed)
        metric_path = out / "metrics.json"
        previous = None if args.overwrite else _load_metrics(metric_path)
        missing = _missing_keys(previous, mode)
        if not missing:
            print(f"[skip] {out}: {mode} metrics complete", flush=True)
            continue
        if previous is not None:
            print(f"[redo] {out}: metrics.json lacks {', '.join(missing)}", flush=True)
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
            evaluated = _evaluate(sample, splits, task_cfg, seed, privacy_only=privacy_only)
            score_arrays = evaluated.pop("_domias_score_arrays")
            run_mode = mode
            if privacy_only and previous is not None and all(k in previous for k in FIDELITY_KEYS):
                # Recomputing DOMIAS must not discard fidelity metrics a full run already
                # computed on this same sample (without --overwrite, samples are reused).
                evaluated.update({k: previous[k] for k in FIDELITY_KEYS if k in previous})
                run_mode = "full"
            save_yaml({**task_cfg, "eval": {**task_cfg["eval"], "privacy_only": privacy_only}},
                      out / "config.yaml")
            save_json(score_arrays, out / "domias_scores.json")
            save_json({
                "stage": output_stage,
                "dataset": dataset,
                "n": "full" if n == "full" else int(n),
                "variant": variant,
                "seed": seed,
                "eval_mode": run_mode,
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
