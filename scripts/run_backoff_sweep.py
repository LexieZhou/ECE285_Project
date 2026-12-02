"""P2-B: support back-off sweep on the `bn_val` graph (counting proxy; PLAN.md P2).

For every (dataset, n, seed) this reads the Stage 1 `bn_val` graph and fits, on the
training split only:

    bnval_backoff_a<alpha>  hierarchical back-off CPTs with a fixed concentration alpha
                            (`BNHDPGenerator(concentration=alpha)`): a CPT row with
                            support s keeps weight s / (s + alpha) on its own counts
    bnval_bdeu_e<ess>       control: BDeu smoothing toward uniform with ess
    bnval_backoff_sel       the alpha chosen by the pre-registered validation rule: the
                            largest alpha whose val NLL <= the seed's neural full_prefix
                            val NLL, else argmin val NLL

Each run is written like a Stage 1 run (`config.yaml`, `metrics.json`, `graph.json`,
`samples.csv`, `per_column_nll.npy`, `train_per_column_nll.npy`) to
`results/stage_b/<dataset>/n<n>/<variant>/seed<s>/`, so loss-based MI (`paired_mi`)
and `scripts/rescore_privacy.py --include-stage-b` pick them up. No test or reference
data is used for fitting or selection.

Example:
    python scripts/run_backoff_sweep.py --jobs 6
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

from tabstruct.baselines.bn_cpt import BNCPTGenerator
from tabstruct.baselines.bn_hdp import BNHDPGenerator
from tabstruct.data.splits import make_splits
from tabstruct.eval.fidelity import tstr, tvd_marginals
from tabstruct.structure.graphs import Graph
from tabstruct.utils import load_config, save_json, save_yaml

ALPHAS = (0.3, 1, 3, 10, 30, 100, 300)
ESS = (1, 10, 100, 1000, 10000)


def _tag(value: float) -> str:
    return f"{value:g}".replace(".", "p")


def sweep_setting(dataset: str, n: int, seed: int, results: str, eval_cfg_path: str,
                  with_tstr: bool, overwrite: bool) -> dict:
    t0 = time.time()
    results_p = Path(results)
    rel = Path(dataset, f"n{n}")
    source = results_p / "stage1" / rel / "bn_val" / f"seed{seed}"
    fp_metrics = results_p / "stage1" / rel / "full_prefix" / f"seed{seed}" / "metrics.json"
    out_root = results_p / "stage_b" / rel
    variants = ([f"bnval_backoff_a{_tag(a)}" for a in ALPHAS]
                + [f"bnval_bdeu_e{_tag(e)}" for e in ESS] + ["bnval_backoff_sel"])
    if not overwrite and all((out_root / v / f"seed{seed}" / "metrics.json").exists() for v in variants):
        return {"dataset": dataset, "n": n, "seed": seed, "written": 0, "seconds": 0.0}

    cfg = yaml.safe_load((source / "config.yaml").read_text())
    eval_cfg = load_config(eval_cfg_path)["eval"]
    splits = make_splits(dataset, n, seed, cfg)
    graph = Graph.from_dict(json.loads((source / "graph.json").read_text()))
    fp_val = float(json.loads(fp_metrics.read_text())["nll_val"])
    target = eval_cfg["tstr_targets"][dataset]
    n_classes = splits.cardinalities[splits.columns.index(target)]

    def write(variant: str, gen, hparams: dict) -> dict:
        nll = {split: -gen.log_prob(getattr(splits, split)) for split in ("train", "val", "test")}
        sample = gen.sample(len(splits.train), seed)
        metrics = {
            "stage": "stage_b", "dataset": dataset, "n": n, "variant": variant, "seed": seed,
            "graph_source": str(source), "hparams": hparams, "n_params": gen.n_params(),
            **{f"nll_{split}": float(arr.sum(1).mean()) for split, arr in nll.items()},
            "full_prefix_nll_val": fp_val,
            "tvd_test": tvd_marginals(splits.test, sample),
        }
        if with_tstr:
            metrics["tstr"] = tstr(sample, splits.test, target, seed=seed, n_classes=n_classes)
            metrics["tstr_target"] = target
        run = out_root / variant / f"seed{seed}"
        run.mkdir(parents=True, exist_ok=True)
        save_yaml({**cfg, "stage_b": {"variant": variant, **hparams,
                                      "graph_source": str(source)}}, run / "config.yaml")
        save_json(graph.to_dict(), run / "graph.json")
        np.save(run / "per_column_nll.npy", nll["test"])
        np.save(run / "train_per_column_nll.npy", nll["train"])
        sample.to_csv(run / "samples.csv", index=False)
        save_json(metrics, run / "metrics.json")
        return metrics

    backoff = {}
    for alpha in ALPHAS:
        gen = BNHDPGenerator(graph, concentration=float(alpha)).fit(splits.train, splits.cardinalities)
        backoff[alpha] = write(f"bnval_backoff_a{_tag(alpha)}", gen, {"alpha": float(alpha)})
    for ess in ESS:
        gen = BNCPTGenerator(graph, "BDeu", float(ess)).fit(splits.train, splits.cardinalities)
        write(f"bnval_bdeu_e{_tag(ess)}", gen, {"prior": "BDeu", "equivalent_sample_size": float(ess)})

    # Pre-registered rule (PLAN.md P2): validation NLL only.
    admissible = [a for a in ALPHAS if backoff[a]["nll_val"] <= fp_val]
    chosen = max(admissible) if admissible else min(ALPHAS, key=lambda a: backoff[a]["nll_val"])
    src = out_root / f"bnval_backoff_a{_tag(chosen)}" / f"seed{seed}"
    dst = out_root / "bnval_backoff_sel" / f"seed{seed}"
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    metrics = json.loads((dst / "metrics.json").read_text())
    metrics.update(variant="bnval_backoff_sel", selected_alpha=float(chosen),
                   selection_admissible=bool(admissible),
                   selection_rule="largest alpha with nll_val <= full_prefix nll_val, "
                                  "else argmin nll_val")
    save_json(metrics, dst / "metrics.json")
    return {"dataset": dataset, "n": n, "seed": seed, "written": len(variants),
            "selected_alpha": float(chosen), "admissible": bool(admissible),
            "seconds": round(time.time() - t0, 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", default="results")
    parser.add_argument("--eval-config", default="configs/stage4.yaml")
    parser.add_argument("--datasets", nargs="+", default=["adult", "child", "insurance", "alarm"])
    parser.add_argument("--n", nargs="+", type=int, dest="ns", default=[500, 5000])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--no-tstr", action="store_true")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    tasks = [(d, n, s) for d in args.datasets for n in args.ns for s in args.seeds]
    failures = []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(sweep_setting, d, n, s, args.results, args.eval_config,
                               not args.no_tstr, args.overwrite): (d, n, s) for d, n, s in tasks}
        for i, future in enumerate(as_completed(futures), 1):
            key = futures[future]
            try:
                record = future.result()
            except Exception:
                failures.append((key, traceback.format_exc()))
                print(f"[{i}/{len(tasks)}] FAILED {key}", flush=True)
                continue
            print(f"[{i}/{len(tasks)}] {record}", flush=True)
    if failures:
        for key, trace in failures:
            print(f"\n--- {key} ---\n{trace}")
        raise SystemExit(f"{len(failures)} settings failed")


if __name__ == "__main__":
    main()
