"""P2-A: rescore saved synthetic samples with three black-box attacks on shared targets.

For each (dataset, n, seed) the MI targets are rebuilt with the Stage 4 config
(`select_membership_targets`), and every variant's saved `samples.csv` is attacked with:

    domias_bn   the Stage 4 DOMIAS (BIC-BN density), recomputed on these targets (control)
    domias_kde  DOMIAS with the structure-free product-kernel density
    dcr         distance to the closest synthetic record

Scores are written in the Stage 4 `domias_scores.json` format to
`<out>/<attack>/<dataset>/n<n>/<variant>/seed<s>/`, so `analyze_privacy_rescore.py`
reads them with `paired_mi` unchanged. Outlier targets rebuilt on another platform can
differ from the saved Stage 4 ones (PLAN.md P2), so all three attacks are recomputed here
on the same targets. Random-target `domias_bn` scores are checked against the saved
Stage 4 scores where those exist.

Samples are looked up in order: the Stage 4 run's source (stage1 / stage3), the Stage 4
dir itself (SMOTE, TVAE), then stage1, stage3 and stage_b (P2-B sweep) directly. With
`--sample-stage` they are read from that stage only, so that e.g. stage 5 stacks are
paired with the stage 5 `full_prefix`, never the Stage 1 one (PLAN.md P4).

Examples:
    python scripts/rescore_privacy.py --jobs 6
    python scripts/rescore_privacy.py --datasets child --n 500 --seeds 0 --variants bn full_prefix
    python scripts/rescore_privacy.py --include-stage-b --jobs 6     # adds P2-B variants
    python scripts/rescore_privacy.py --sample-stage stage5 --check-stage stage4_p4 \
        --out results/privacy_rescore_p4 --jobs 6 --variants full_prefix bn_val stack \
        stack4 stack_hard val_pick ens_full_prefix ens_bn_val            # P4
"""

from __future__ import annotations

import argparse
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

from tabstruct.data.splits import make_splits
from tabstruct.eval.privacy import (
    dcr_scores,
    fit_bn_density,
    kde_log_density,
    loo_duplicate_counts,
    select_kde_bandwidth,
    select_membership_targets,
)
from tabstruct.utils import load_config, save_json

ATTACKS = ("domias_bn", "domias_kde", "dcr")
# Our-environment variants (PLAN.md "Environments"); the teammate-only SCSA ablations are
# left out so that no comparison pairs runs from the two environments.
DEFAULT_VARIANTS = [
    "marginal", "full_prefix", "bn", "random_dag_0", "random_dag_1", "random_dag_2",
    "random_dag_3", "random_dag_4", "bn_cpt", "bn_hdp", "true_dag", "full_prefix_trueorder",
    "bn_bdeu", "bn_val", "bn_bdeu_cpt", "bn_val_cpt", "scsa", "scsa_const_gate",
    "smote", "tvae",
]


def sample_path(
    results: Path, dataset: str, n: int, variant: str, seed: int, sample_stage: str | None = None
) -> Path | None:
    rel = Path(dataset, f"n{n}", variant, f"seed{seed}")
    if sample_stage is not None:  # one stage only: no fallback to another stage's run
        path = results / sample_stage / rel / "samples.csv"
        return path if path.exists() else None
    metrics = results / "stage4" / rel / "metrics.json"
    if metrics.exists():
        source = json.loads(metrics.read_text()).get("source_stage")
        if source in ("stage1", "stage3"):
            path = results / source / rel / "samples.csv"
        else:
            path = results / "stage4" / rel / "samples.csv"
        if path.exists():
            return path
    for stage in ("stage1", "stage3", "stage_b"):
        path = results / stage / rel / "samples.csv"
        if path.exists():
            return path
    return None


def stage_b_variants(results: Path) -> list[str]:
    return sorted({p.name for p in (results / "stage_b").glob("*/n*/*") if p.is_dir()})


def _done(out: Path, dataset: str, n: int, variant: str, seed: int) -> bool:
    rel = Path(dataset, f"n{n}", variant, f"seed{seed}", "domias_scores.json")
    return all((out / attack / rel).exists() for attack in ATTACKS)


def rescore_setting(
    dataset: str, n: int, seed: int, variants: list[str], cfg_path: str,
    results: str, out: str, overwrite: bool,
    sample_stage: str | None = None, check_stage: str = "stage4",
) -> dict:
    """Attack every variant of one (dataset, n, seed); returns a log record."""
    t0 = time.time()
    results_p, out_p = Path(results), Path(out)
    todo = {}
    for variant in variants:
        path = sample_path(results_p, dataset, n, variant, seed, sample_stage)
        if path is not None and (overwrite or not _done(out_p, dataset, n, variant, seed)):
            todo[variant] = path
    if not todo:
        return {"dataset": dataset, "n": n, "seed": seed, "scored": [], "seconds": 0.0}

    cfg = load_config(cfg_path)
    splits = make_splits(dataset, n, seed, cfg)
    cards = splits.cardinalities
    targets, labels = select_membership_targets(
        splits.train, splits.test, count=int(cfg["eval"]["n_mi_targets"]), seed=seed,
        k=int(cfg["eval"].get("vulnerability_k", 5)),
    )
    combined = pd.concat([targets["random"], targets["outlier"]], ignore_index=True)
    n_random = len(targets["random"])
    loo_dup = {mode: loo_duplicate_counts(splits.train, targets[mode], labels)
               for mode in ("random", "outlier")}
    domias_cfg = cfg["eval"].get("domias", {})
    bn_kwargs = {"max_indegree": int(domias_cfg.get("max_indegree", 3)),
                 "equivalent_sample_size": float(domias_cfg.get("equivalent_sample_size", 1.0))}
    ref_bn = fit_bn_density(splits.reference, cards, **bn_kwargs).log_prob(combined).sum(1)
    ref_bandwidth = select_kde_bandwidth(splits.reference, cards, seed=seed)
    ref_kde = kde_log_density(splits.reference, combined, cards, ref_bandwidth)

    checks = {}
    for variant, path in todo.items():
        synth = pd.read_csv(path)
        if list(synth.columns) != splits.columns or len(synth) != len(splits.train):
            raise ValueError(f"{path}: columns or row count do not match the split")
        synth = synth.astype(np.int64)
        synth_bandwidth = select_kde_bandwidth(synth, cards, seed=seed)
        scores = {
            "domias_bn": fit_bn_density(synth, cards, **bn_kwargs).log_prob(combined).sum(1) - ref_bn,
            "domias_kde": kde_log_density(synth, combined, cards, synth_bandwidth) - ref_kde,
            "dcr": dcr_scores(combined, synth, cards),
        }
        for attack, values in scores.items():
            payload = {
                mode: {"scores": part.tolist(), "is_member": labels.tolist(),
                       "loo_duplicates": loo_dup[mode].tolist()}
                for mode, part in (("random", values[:n_random]), ("outlier", values[n_random:]))
            }
            run = out_p / attack / dataset / f"n{n}" / variant / f"seed{seed}"
            run.mkdir(parents=True, exist_ok=True)
            save_json(payload, run / "domias_scores.json")
            save_json({"samples": str(path), "kde_synth_bandwidth": synth_bandwidth,
                       "kde_reference_bandwidth": ref_bandwidth}, run / "meta.json")
        saved = results_p / check_stage / dataset / f"n{n}" / variant / f"seed{seed}" / "domias_scores.json"
        if saved.exists():
            old = np.asarray(json.loads(saved.read_text())["random"]["scores"])
            checks[variant] = float(np.abs(old - scores["domias_bn"][:n_random]).max())
    return {"dataset": dataset, "n": n, "seed": seed, "scored": sorted(todo),
            "random_domias_bn_max_abs_diff_vs_stage4": checks,
            "seconds": round(time.time() - t0, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/stage4.yaml")
    parser.add_argument("--results", default="results")
    parser.add_argument("--out", default="results/privacy_rescore")
    parser.add_argument("--datasets", nargs="+", default=["adult", "child", "insurance", "alarm"])
    parser.add_argument("--n", nargs="+", type=int, dest="ns", default=[500, 5000])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    parser.add_argument("--include-stage-b", action="store_true",
                        help="also score every variant found under results/stage_b")
    parser.add_argument("--sample-stage",
                        help="read samples from results/<stage> only (e.g. stage5)")
    parser.add_argument("--check-stage", default="stage4",
                        help="stage whose saved DOMIAS scores the domias_bn rescore is checked against")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    variants = list(args.variants)
    if args.include_stage_b:
        variants += [v for v in stage_b_variants(Path(args.results)) if v not in variants]
    tasks = [(d, n, s) for d in args.datasets for n in args.ns for s in args.seeds]
    log_path = Path(args.out) / "rescore_log.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    failures = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool, log_path.open("a") as log:
        futures = {
            pool.submit(rescore_setting, d, n, s, variants, args.config, args.results,
                        args.out, args.overwrite, args.sample_stage, args.check_stage): (d, n, s)
            for d, n, s in tasks
        }
        for i, future in enumerate(as_completed(futures), 1):
            key = futures[future]
            try:
                record = future.result()
            except Exception:  # keep going; report at the end
                failures.append((key, traceback.format_exc()))
                print(f"[{i}/{len(tasks)}] FAILED {key}", flush=True)
                continue
            log.write(json.dumps(record) + "\n")
            log.flush()
            diffs = record.get("random_domias_bn_max_abs_diff_vs_stage4", {})
            worst = max(diffs.values()) if diffs else float("nan")
            print(f"[{i}/{len(tasks)}] {key}: {len(record['scored'])} variants, "
                  f"{record['seconds']}s, max |domias_bn - stage4| (random) = {worst:.2e}",
                  flush=True)
    if failures:
        for key, trace in failures:
            print(f"\n--- {key} ---\n{trace}")
        raise SystemExit(f"{len(failures)} settings failed")


if __name__ == "__main__":
    main()
