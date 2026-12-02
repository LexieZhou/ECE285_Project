"""Single-run entry point: one (dataset, n, variant, seed) -> one results directory.

    python -m tabstruct.train --config configs/default.yaml \
        --dataset adult --n 500 --variant bn --seed 0

Writes config.yaml, graph.json, metrics.json, per_column_nll.npy (test),
train_per_column_nll.npy, val_per_column_nll.npy and samples.csv to
results/<stage>/<dataset>/n<n>/<variant>/seed<s>/; neural runs also write model.pt.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import itertools
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from tabstruct.baselines.bn_cpt import BNCPTGenerator
from tabstruct.baselines.bn_hdp import BNHDPGenerator
from tabstruct.data import DATASETS, bnlearn
from tabstruct.data.splits import DataSplits, make_splits
from tabstruct.eval.nll import summarize_nll
from tabstruct.models.masked_transformer import MaskedTabularTransformer
from tabstruct.models.masks import build_attention_mask
from tabstruct.models.sampler import ancestral_sample, ancestral_sample_scsa
from tabstruct.models.scsa import SCSA, gate_by_bucket
from tabstruct.models.support import SupportTable
from tabstruct.structure.graphs import Graph
from tabstruct.structure.learn_bn import graph_from_dag, learn_bn
from tabstruct.structure.random_dag import degree_matched_random_dag
from tabstruct.structure.select import select_structure
from tabstruct.utils import (
    load_config,
    resolve_device,
    run_dir,
    save_json,
    save_yaml,
    set_seed,
)

NEURAL_VARIANTS = (
    "marginal", "full_prefix", "bn", "true_dag", "full_prefix_trueorder", "bn_bdeu", "bn_val",
)
# Counting (smoothed-CPT) BNs; bn_bdeu_cpt / bn_val_cpt use the bn_bdeu / bn_val graph.
CPT_VARIANTS = ("bn_cpt", "bn_bdeu_cpt", "bn_val_cpt")
RANDOM_DAG = re.compile(r"random_dag_(\d+)")
# Variants that are not neural graph variants but still use the learned BN's graph/order.
BN_GRAPH_VARIANTS = ("bn_cpt", "bn_hdp", "smote", "tvae")
# SCSA variants whose BN component uses another structure (P3). Maps the run's variant
# name to the SCSA model variant it trains; the graph comes from `build_graph`.
SCSA_MODEL_VARIANT = {"scsa_const_gate_bnval": "scsa_const_gate"}
# `<variant>_init<k>`: the same split, graph and hyperparameters as `<variant>`, with a
# different initialization and batch order (ensemble controls, PLAN.md P4).
INIT_VARIANT = re.compile(r"(.+)_init(\d+)")
INIT_SEED_STRIDE = 1000


def split_init(variant: str) -> tuple[str, int]:
    """`full_prefix_init1` -> (`full_prefix`, 1); a plain variant -> (variant, 0)."""
    if match := INIT_VARIANT.fullmatch(variant):
        return match.group(1), int(match.group(2))
    return variant, 0


def parse_n(value: str) -> int | None:
    """`--n full` means the whole training pool."""
    return None if value == "full" else int(value)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--n", required=True, type=parse_n, help="training rows, or 'full'")
    parser.add_argument("--variant", required=True, help="see CLAUDE.md for variant names")
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--stage", default="stage1")
    return parser.parse_args(argv)


def build_graph(
    variant: str,
    splits: DataSplits,
    cfg: dict[str, Any],
    rng: np.random.Generator,
    log: dict[str, Any] | None = None,
) -> Graph:
    """Map a variant name to its conditioning graph.

    `bn`, `random_dag_<k>`, `bn_bdeu` and `bn_val` share the learned (BIC) BN's
    topological order; `true_dag` and `full_prefix_trueorder` use the true DAG's order
    (bnlearn only). `bn_bdeu` searches with the BDeu score and `bn_val` picks a structure
    score on validation NLL (`structure.select_structure`), both restricted to that order
    so only the conditioning sets differ from `full_prefix`. `rng` must be fresh from
    `set_seed`: random DAG k comes from its k-th spawned stream, so it does not depend on
    which other variants ran. Structure choices are recorded in `log` (saved in
    metrics.json).
    """
    if variant in ("true_dag", "full_prefix_trueorder"):
        if splits.true_model is None:
            raise ValueError(f"{variant} needs a dataset with a known DAG")
        index = {col: i for i, col in enumerate(splits.columns)}
        edges = [(index[u], index[v]) for u, v in splits.true_model.edges()]
        true = graph_from_dag(edges, len(splits.columns), name="true_dag")
        if variant == "true_dag":
            return true
        return dataclasses.replace(Graph.full_prefix(true.order), name=variant)

    max_indegree = cfg["structure"]["max_indegree"]
    bn = learn_bn(splits.train, max_indegree=max_indegree)
    if variant in ("bn_bdeu", "bn_bdeu_cpt"):
        ess = float(cfg["structure"]["bdeu_ess"])
        if log is not None:
            log["structure_score"] = {"score": "bdeu", "equivalent_sample_size": ess}
        return learn_bn(splits.train, max_indegree=max_indegree, score="bdeu",
                        equivalent_sample_size=ess, order=bn.order, name="bn_bdeu")
    if variant in ("bn_val", "bn_val_cpt", "scsa_const_gate_bnval"):
        graph, records = select_structure(
            splits.train, splits.val, splits.cardinalities, cfg["structure"]["val_candidates"],
            cfg["baselines"]["bn_cpt"]["smoothing_grid"], max_indegree, order=bn.order,
        )
        if log is not None:
            log["structure_search"] = records
            log["structure_score"] = {k: v for k, v in next(r for r in records if r.get("selected")).items()
                                      if k in ("score", "equivalent_sample_size")}
        return graph
    if variant == "marginal":
        return Graph.marginal(bn.order)
    if variant == "full_prefix":
        return Graph.full_prefix(bn.order)
    if match := RANDOM_DAG.fullmatch(variant):
        k, n_dags = int(match.group(1)), cfg["structure"]["n_random_dags"]
        if k >= n_dags:
            raise ValueError(f"{variant}: structure.n_random_dags is {n_dags}")
        return degree_matched_random_dag(bn, rng.spawn(n_dags)[k], name=variant)
    if variant == "bn" or variant in BN_GRAPH_VARIANTS or variant.startswith("scsa"):
        return bn
    raise ValueError(f"unknown variant: {variant}")


def hparam_configs(cfg: dict[str, Any]) -> list[dict[str, float]]:
    """Every combination in cfg.train.hparam_grid, or the defaults if there is no grid."""
    defaults = {
        "lr": cfg["train"]["lr"],
        "weight_decay": cfg["train"]["weight_decay"],
        "dropout": cfg["model"]["dropout"],
    }
    grid = cfg["train"].get("hparam_grid")
    if not grid:
        return [defaults]
    return [{**defaults, **dict(zip(grid, values))} for values in itertools.product(*grid.values())]


def hparam_candidates(
    cfg: dict[str, Any], seed: int, out: Path, base_variant: str | None = None
) -> tuple[list[dict[str, float]], str]:
    """Hyperparameters to train in this run, and where they come from.

    Without a grid: the defaults. At cfg.train.hparam_seed: every grid combination. Any
    other seed reuses the choice of the hparam_seed run of the same (stage, dataset, n,
    variant), which must already exist. A `<variant>_init<k>` run passes `base_variant`
    and reuses the choice of `<variant>`'s hparam_seed run at every seed, so it differs
    from `<variant>` only in its initialization.
    """
    if not cfg["train"].get("hparam_grid"):
        return hparam_configs(cfg), "default"
    hparam_seed = cfg["train"]["hparam_seed"]
    if seed == hparam_seed and base_variant is None:
        return hparam_configs(cfg), "search"
    source_dir = out.parent if base_variant is None else out.parent.parent / base_variant
    source = source_dir / f"seed{hparam_seed}" / "metrics.json"
    if not source.exists():
        raise FileNotFoundError(f"{source} missing: run seed {hparam_seed} first, it selects hyperparameters")
    selected = json.loads(source.read_text())
    if selected.get("hparams_from") != "search":
        raise ValueError(f"{source} did not search the hyperparameter grid")
    label = f"seed{hparam_seed}"
    return [selected["hparams"]], label if base_variant is None else f"{base_variant}/{label}"


@torch.no_grad()
def per_column_nll(
    model: MaskedTabularTransformer, x: torch.Tensor, attn_mask: torch.Tensor, batch_size: int = 4096
) -> np.ndarray:
    """-log p(x_j | x_C(j)) in eval mode, shape [N, d] in position order."""
    model.eval()
    return torch.cat([-model.log_prob(xb, attn_mask) for xb in x.split(batch_size)]).cpu().numpy()


def train_model(
    x_train: torch.Tensor,
    x_val: torch.Tensor,
    cardinalities: list[int],
    attn_mask: torch.Tensor,
    hparams: dict[str, float],
    cfg: dict[str, Any],
) -> tuple[MaskedTabularTransformer, dict[str, Any]]:
    """AdamW on mean NLL (nats/row) with early stopping on validation NLL; returns the
    best-validation model and a training summary. The model lives on `x_train`'s device;
    batch order is drawn on the CPU, so it is the same on every device."""
    model_cfg, train_cfg = cfg["model"], cfg["train"]
    model = MaskedTabularTransformer(
        cardinalities,
        dim=model_cfg["dim"],
        n_heads=model_cfg["n_heads"],
        n_layers=model_cfg["n_layers"],
        dropout=hparams["dropout"],
    ).to(x_train.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=hparams["lr"], weight_decay=hparams["weight_decay"]
    )
    best_nll, best_epoch, best_state = math.inf, 0, None
    start = time.perf_counter()
    for epoch in range(1, train_cfg["max_epochs"] + 1):
        model.train()
        for idx in torch.randperm(len(x_train)).split(train_cfg["batch_size"]):
            loss = -model.log_prob(x_train[idx], attn_mask).sum(1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        nll_val = float(per_column_nll(model, x_val, attn_mask).sum(1).mean())
        if nll_val < best_nll:
            best_nll, best_epoch, best_state = nll_val, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= train_cfg["patience"]:
            break
    model.load_state_dict(best_state)
    return model, {
        "nll_val": best_nll,
        "best_epoch": best_epoch,
        "epochs": epoch,
        "train_seconds": time.perf_counter() - start,
    }


def is_neural(variant: str) -> bool:
    variant = split_init(variant)[0]
    return (
        variant in NEURAL_VARIANTS
        or variant.startswith("scsa")
        or RANDOM_DAG.fullmatch(variant) is not None
    )


def fit_neural(
    splits: DataSplits,
    graph: Graph,
    cfg: dict[str, Any],
    seed: int,
    candidates: list[dict[str, float]] | None,
    out: Path | None = None,
    init: int = 0,
) -> tuple[dict[str, np.ndarray], pd.DataFrame, dict[str, Any]]:
    """Masked Transformer: every combination in `candidates` (default:
    `hparam_configs(cfg)`) is trained and the lowest validation NLL is kept.

    `init` > 0 changes only the torch seed (initialization, batch order, sampling). If
    `out` is given, the selected model is saved to out/model.pt as a CPU state dict;
    graph.json, config.yaml and the `hparams` in metrics.json are enough to rebuild it
    (`stack_runs.load_component_model`)."""
    order = graph.order
    torch_seed = seed + INIT_SEED_STRIDE * init
    cardinalities = [splits.cardinalities[c] for c in order]
    device = resolve_device(cfg["train"]["device"])
    x = {
        split: torch.as_tensor(getattr(splits, split).to_numpy()[:, order], device=device)
        for split in ("train", "val", "test")
    }
    attn_mask = build_attention_mask(graph.parents).to(device)

    search, best = [], None
    for hparams in candidates or hparam_configs(cfg):
        torch.manual_seed(torch_seed)  # same init and batch order for every combination
        model, info = train_model(x["train"], x["val"], cardinalities, attn_mask, hparams, cfg)
        search.append({**hparams, **info})
        if best is None or info["nll_val"] < best[1]["nll_val"]:
            best = (model, info, hparams)
    model, info, hparams = best

    nll = {split: per_column_nll(model, xs, attn_mask) for split, xs in x.items()}
    samples = ancestral_sample(
        model, attn_mask, len(splits.train), torch.Generator(device).manual_seed(torch_seed)
    ).cpu().numpy()
    samples_original = np.empty_like(samples)
    samples_original[:, order] = samples
    if out is not None:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "model.pt")
    info = {
        "n_params": sum(p.numel() for p in model.parameters()),
        "device": device.type,
        "hparams": hparams,
        "best_epoch": info["best_epoch"],
        "epochs": info["epochs"],
        "train_seconds": sum(s["train_seconds"] for s in search),
    }
    if init:
        info["init"] = init
        info["torch_seed"] = torch_seed
    if len(search) > 1:
        info["hparam_search"] = search
    return nll, pd.DataFrame(samples_original, columns=splits.columns), info


def fit_scsa(
    variant: str,
    splits: DataSplits,
    graph: Graph,
    cfg: dict[str, Any],
    seed: int,
    candidates: list[dict[str, float]] | None,
    out: Path | None = None,
) -> tuple[dict[str, np.ndarray], pd.DataFrame, dict[str, Any]]:
    """Fit SCSA or one of its planned ablations using support from the training rows.

    If `out` is given, the selected model (best hyperparameters, best validation epoch)
    is saved to out/model.pt as a CPU state dict; graph.json, config.yaml and the
    `hparams` in metrics.json are enough to rebuild it."""
    order = graph.order
    cardinalities = [splits.cardinalities[c] for c in order]
    device = resolve_device(cfg["train"]["device"])
    x = {
        split: torch.as_tensor(getattr(splits, split).to_numpy()[:, order], device=device)
        for split in ("train", "val", "test")
    }
    d = len(order)
    prefix = [list(range(j)) for j in range(d)]
    support_table = SupportTable(graph.parents + prefix).fit(x["train"].cpu().numpy())

    def support_of(split: str, leave_one_out: bool) -> tuple[torch.Tensor, torch.Tensor]:
        arr = support_table.counts(x[split].cpu().numpy(), leave_one_out=leave_one_out)
        return (
            torch.as_tensor(arr[:, :d], device=device),
            torch.as_tensor(arr[:, d:], device=device),
        )

    # Gate inputs. Training batches use leave-one-out support (invariant 5), except in
    # the no-LOO ablation, so a training row does not count itself. Every evaluation,
    # training rows included, uses raw counts: the released model cannot tell members
    # from non-members, so raw counts give the likelihood a membership attacker sees.
    train_loo = variant != "scsa_no_loo"
    train_support = support_of("train", leave_one_out=train_loo)
    support = {split: support_of(split, leave_one_out=False) for split in x}
    model_cfg, train_cfg = cfg["model"], cfg["train"]
    candidate_list = candidates or hparam_configs(cfg)
    search, best = [], None
    checkpoint_path = out / "scsa_resume.pt" if out is not None else None
    checkpoint_signature = {
        "variant": variant,
        "seed": seed,
        "candidates": candidate_list,
        "model": model_cfg,
        "train": train_cfg,
        "scsa": cfg.get("scsa", {}),
        "cardinalities": cardinalities,
        "parents": graph.parents,
        "split_sizes": {name: len(frame) for name, frame in (
            ("train", splits.train), ("val", splits.val), ("test", splits.test)
        )},
    }
    resume = None
    if checkpoint_path is not None and checkpoint_path.exists():
        resume = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if resume.get("format_version") != 1 or resume.get("signature") != checkpoint_signature:
            raise ValueError(
                f"Existing SCSA checkpoint {checkpoint_path} does not match this run. "
                "Move it aside before starting a different configuration."
            )
        search = resume["search"]
        if resume["best"] is not None:
            saved_best = resume["best"]
            best = (None, saved_best["info"], saved_best["hparams"], saved_best["state"])

    def save_checkpoint(payload: dict[str, Any]) -> None:
        if checkpoint_path is None:
            return
        payload.update({
            "format_version": 1,
            "signature": checkpoint_signature,
            "search": search,
            "best": None if best is None else {
                "info": best[1], "hparams": best[2], "state": best[3]
            },
            "torch_rng": torch.get_rng_state(),
            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy_rng": np.random.get_state(),
            "python_rng": random.getstate(),
        })
        temporary = checkpoint_path.with_suffix(".tmp")
        torch.save(payload, temporary)
        os.replace(temporary, checkpoint_path)

    candidate_start = resume["candidate_index"] if resume is not None else 0
    for candidate_index in range(candidate_start, len(candidate_list)):
        hparams = candidate_list[candidate_index]
        torch.manual_seed(seed)
        backbone = MaskedTabularTransformer(
            cardinalities,
            dim=model_cfg["dim"],
            n_heads=model_cfg["n_heads"],
            n_layers=model_cfg["n_layers"],
            dropout=hparams["dropout"],
        )
        model = SCSA(
            backbone,
            graph.parents,
            gate_hidden=cfg.get("scsa", {}).get("gate_hidden", 16),
            variant=SCSA_MODEL_VARIANT.get(variant, variant),
            support_threshold=cfg.get("scsa", {}).get("support_threshold", 20),
        ).to(device)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=hparams["lr"], weight_decay=hparams["weight_decay"]
        )
        best_nll, best_epoch, best_state = math.inf, 0, None
        elapsed_before = 0.0
        first_epoch = 1
        candidate_finished = False
        resumed_last_epoch = 0
        if resume is not None and resume["candidate_index"] == candidate_index:
            if resume["phase"] == "training":
                model.load_state_dict(resume["model_state"])
                optimizer.load_state_dict(resume["optimizer_state"])
                best_nll = resume["candidate_best_nll"]
                best_epoch = resume["candidate_best_epoch"]
                best_state = resume["candidate_best_state"]
                elapsed_before = resume["candidate_elapsed_seconds"]
                first_epoch = resume["next_epoch"]
                resumed_last_epoch = first_epoch - 1
                candidate_finished = resume.get("stop_after_epoch", False)
                if candidate_finished:
                    first_epoch = train_cfg["max_epochs"] + 1
                torch.set_rng_state(resume["torch_rng"])
                if torch.cuda.is_available() and resume["cuda_rng"] is not None:
                    torch.cuda.set_rng_state_all(resume["cuda_rng"])
                np.random.set_state(resume["numpy_rng"])
                random.setstate(resume["python_rng"])
        start = time.perf_counter()
        last_epoch = resumed_last_epoch if candidate_finished else first_epoch - 1
        for epoch in range(first_epoch, train_cfg["max_epochs"] + 1):
            last_epoch = epoch
            model.train()
            for idx in torch.randperm(len(x["train"])).split(train_cfg["batch_size"]):
                mixture, components, _ = model(
                    x["train"][idx], train_support[0][idx], train_support[1][idx]
                )
                mixture_loss = -mixture.sum(1).mean()
                active_components = 2 if variant == "scsa_two_comp" else 3
                aux_loss = -components[..., :active_components].mean(dim=-1).sum(1).mean()
                loss = mixture_loss + cfg.get("scsa", {}).get("aux_weight", 0.1) * aux_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            model.eval()
            with torch.no_grad():
                val_nll = torch.cat([
                    -model(xb, sbn, sfull)[0].sum(1)
                    for xb, sbn, sfull in zip(
                        x["val"].split(4096),
                        support["val"][0].split(4096),
                        support["val"][1].split(4096),
                    )
                ]).mean().item()
            if val_nll < best_nll:
                best_nll, best_epoch = val_nll, epoch
                best_state = copy.deepcopy(model.state_dict())
            stop_early = val_nll >= best_nll and epoch - best_epoch >= train_cfg["patience"]
            elapsed = elapsed_before + time.perf_counter() - start
            save_checkpoint({
                "phase": "training",
                "candidate_index": candidate_index,
                "next_epoch": epoch + 1,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "candidate_best_nll": best_nll,
                "candidate_best_epoch": best_epoch,
                "candidate_best_state": best_state,
                "candidate_elapsed_seconds": elapsed,
                "stop_after_epoch": stop_early or epoch >= train_cfg["max_epochs"],
            })
            if stop_early:
                break
        if last_epoch == 0 or best_state is None:
            raise RuntimeError("SCSA candidate checkpoint has no completed training epoch")
        model.load_state_dict(best_state)
        info = {
            "nll_val": best_nll,
            "best_epoch": best_epoch,
            "epochs": last_epoch,
            "train_seconds": elapsed_before + time.perf_counter() - start,
        }
        search.append({**hparams, **info})
        if best is None or best_nll < best[1]["nll_val"]:
            best = (model, info, hparams, copy.deepcopy(model.state_dict()))
        save_checkpoint({"phase": "next_candidate", "candidate_index": candidate_index + 1})
        resume = None

    if best is None:
        # All candidates may already have completed when the pod was interrupted.
        if resume is None or resume["best"] is None:
            raise RuntimeError("SCSA checkpoint contains no completed hyperparameter candidate")
        saved_best = resume["best"]
        best = (None, saved_best["info"], saved_best["hparams"], saved_best["state"])
    _, info, hparams, best_state = best
    torch.manual_seed(seed)
    backbone = MaskedTabularTransformer(
        cardinalities, dim=model_cfg["dim"], n_heads=model_cfg["n_heads"],
        n_layers=model_cfg["n_layers"], dropout=hparams["dropout"],
    )
    model = SCSA(
        backbone, graph.parents,
        gate_hidden=cfg.get("scsa", {}).get("gate_hidden", 16),
        variant=SCSA_MODEL_VARIANT.get(variant, variant),
        support_threshold=cfg.get("scsa", {}).get("support_threshold", 20),
    ).to(device)
    model.load_state_dict(best_state)
    nll = {}
    for split in x:
        model.eval()
        with torch.no_grad():
            nll[split] = torch.cat([
                -model(xb, sbn, sfull)[0]
                for xb, sbn, sfull in zip(
                    x[split].split(4096),
                    support[split][0].split(4096),
                    support[split][1].split(4096),
                )
            ]).cpu().numpy()

    sampled = ancestral_sample_scsa(
        model,
        x["train"],
        len(splits.train),
        torch.Generator(device).manual_seed(seed),
    ).cpu().numpy()
    samples_original = np.empty_like(sampled)
    samples_original[:, order] = sampled
    # Gate weights [N, d, 3] on test rows (non-members) and training rows (members), both
    # with raw support, summarized per support bucket of each conditioning set.
    gate_weights = {}
    with torch.no_grad():
        for split in ("test", "train"):
            gate_weights[split] = torch.cat([
                model(xb, sbn, sfull)[2]
                for xb, sbn, sfull in zip(
                    x[split].split(4096),
                    support[split][0].split(4096),
                    support[split][1].split(4096),
                )
            ]).cpu().numpy()
    gate_mean = gate_weights["test"].reshape(-1, 3).mean(0).tolist()
    gate_by_support = {
        split: {
            kind: gate_by_bucket(gate_weights[split], support[split][k].cpu().numpy())
            for k, kind in enumerate(("bn", "full_prefix"))
        }
        for split in gate_weights
    }
    if out is not None:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out / "model.pt")
    info = {
        "n_params": sum(p.numel() for p in model.parameters()),
        "device": device.type,
        "hparams": hparams,
        "best_epoch": info["best_epoch"],
        "epochs": info["epochs"],
        "train_seconds": sum(item["train_seconds"] for item in search),
        "scsa_gate_mean": gate_mean,
        "scsa_gate_by_support": gate_by_support,
        "scsa_gate_components": (
            ["bn", "full_prefix"]
            if variant == "scsa_two_comp"
            else ["bn", "full_prefix", "marginal"]
        ),
        "scsa_aux_weight": cfg.get("scsa", {}).get("aux_weight", 0.1),
        "scsa_train_support": "loo" if train_loo else "raw",
        "scsa_eval_support": "raw",
    }
    if len(search) > 1:
        info["hparam_search"] = search
    return nll, pd.DataFrame(samples_original, columns=splits.columns), info


def fit_bn_cpt(
    splits: DataSplits, graph: Graph, cfg: dict[str, Any], seed: int
) -> tuple[dict[str, np.ndarray], pd.DataFrame, dict[str, Any]]:
    """Smoothed-CPT BN on the learned graph; the smoothing in
    cfg.baselines.bn_cpt.smoothing_grid is selected on validation NLL in every run
    (fitting takes milliseconds)."""
    search, best = [], None
    for hparams in cfg["baselines"]["bn_cpt"]["smoothing_grid"]:
        gen = BNCPTGenerator(graph, **hparams).fit(splits.train, splits.cardinalities)
        nll_val = float(-gen.log_prob(splits.val).sum(1).mean())
        search.append({**hparams, "nll_val": nll_val})
        if best is None or nll_val < best[1]:
            best = (gen, nll_val, hparams)
    gen, _, hparams = best
    nll = {split: -gen.log_prob(getattr(splits, split)) for split in ("train", "val", "test")}
    info = {"n_params": gen.n_params(), "device": "cpu", "hparams": hparams, "hparam_search": search}
    return nll, gen.sample(len(splits.train), seed), info


def fit_bn_hdp(
    splits: DataSplits, graph: Graph, cfg: dict[str, Any], seed: int
) -> tuple[dict[str, np.ndarray], pd.DataFrame, dict[str, Any]]:
    """Hierarchically smoothed BN on the learned graph; the concentrations are fit by
    leave-one-out on the training split, and their lower bound in
    cfg.baselines.bn_hdp.min_concentration_grid is selected on validation NLL."""
    search, best = [], None
    for min_concentration in cfg["baselines"]["bn_hdp"]["min_concentration_grid"]:
        gen = BNHDPGenerator(graph, min_concentration=min_concentration)
        gen.fit(splits.train, splits.cardinalities)
        nll_val = float(-gen.log_prob(splits.val).sum(1).mean())
        search.append({"min_concentration": min_concentration, "nll_val": nll_val})
        if best is None or nll_val < best[1]:
            best = (gen, nll_val, min_concentration)
    gen, _, min_concentration = best
    nll = {split: -gen.log_prob(getattr(splits, split)) for split in ("train", "val", "test")}
    names = [splits.columns[c] for c in graph.order]
    info = {
        "n_params": gen.n_params(),
        "device": "cpu",
        "hparams": {
            "min_concentration": min_concentration,
            "concentrations": dict(zip(names, gen.concentrations)),
            "parent_orders": {
                names[j]: [names[p] for p in tree] for j, tree in enumerate(gen.parent_orders)
            },
        },
        "hparam_search": search,
    }
    return nll, gen.sample(len(splits.train), seed), info


def fit_and_evaluate(
    variant: str,
    splits: DataSplits,
    graph: Graph,
    cfg: dict[str, Any],
    out: Path,
    seed: int,
    candidates: list[dict[str, float]] | None = None,
) -> dict[str, Any]:
    """Fit `variant` (model selection on splits.val only), sample, compute metrics and
    write per_column_nll.npy (test), train_per_column_nll.npy, val_per_column_nll.npy and
    samples.csv to `out` (neural variants also write model.pt). Row r of
    train_per_column_nll.npy is row r of splits.train (loss-based MI, Stage 2), and row r
    of val_per_column_nll.npy is row r of splits.val (stacking weights, PLAN.md P4).
    `candidates` are the neural hyperparameters to try (see `fit_neural`)."""
    base, init = split_init(variant)
    if init and (base.startswith("scsa") or not is_neural(base)):
        raise ValueError(f"{variant}: _init<k> is only defined for the masked-Transformer variants")
    if variant.startswith("scsa"):
        nll, samples, info = fit_scsa(variant, splits, graph, cfg, seed, candidates, out)
    elif is_neural(variant):
        nll, samples, info = fit_neural(splits, graph, cfg, seed, candidates, out, init)
    elif variant in CPT_VARIANTS:
        nll, samples, info = fit_bn_cpt(splits, graph, cfg, seed)
    elif variant == "bn_hdp":
        nll, samples, info = fit_bn_hdp(splits, graph, cfg, seed)
    else:
        raise NotImplementedError(f"variant {variant!r} is not implemented yet")

    np.save(out / "per_column_nll.npy", nll["test"])
    np.save(out / "train_per_column_nll.npy", nll["train"])
    np.save(out / "val_per_column_nll.npy", nll["val"])
    samples.to_csv(out / "samples.csv", index=False)
    test = summarize_nll(nll["test"], [splits.columns[c] for c in graph.order])
    metrics: dict[str, Any] = {
        "variant": variant,
        "n_train": len(splits.train),
        "n_val": len(splits.val),
        "n_test": len(splits.test),
        "d": len(graph.order),
        **info,
        "nll_train": float(nll["train"].sum(1).mean()),
        "nll_val": float(nll["val"].sum(1).mean()),
        "nll_test": test["nll"],
        "nll_test_per_column": test["per_column"],
    }
    if splits.true_model is not None:
        true_log_p = bnlearn.true_log_likelihood(
            splits.true_model, bnlearn.decode(splits.true_model, splits.test)
        )
        metrics["true_nll_test"] = float(-true_log_p.mean())
        metrics["excess_nll_test"] = test["nll"] - metrics["true_nll_test"]
    return metrics


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = load_config(args.config)
    rng = set_seed(args.seed)
    out = run_dir(
        cfg["paths"]["results_dir"], args.stage, args.dataset, args.n, args.variant, args.seed
    )
    save_yaml({**cfg, "run": vars(args)}, out / "config.yaml")

    splits = make_splits(args.dataset, args.n, args.seed, cfg)
    structure_log: dict[str, Any] = {}
    base, init = split_init(args.variant)
    graph = build_graph(base, splits, cfg, rng, structure_log)
    save_json(graph.to_dict(), out / "graph.json")

    if is_neural(args.variant):
        candidates, hparams_from = hparam_candidates(
            cfg, args.seed, out, base_variant=base if init else None
        )
    else:  # classical baselines are cheap and search in every run
        candidates, hparams_from = None, "search"
    metrics = fit_and_evaluate(args.variant, splits, graph, cfg, out, args.seed, candidates)
    metrics["hparams_from"] = hparams_from
    metrics["structure_edges"] = sum(graph.in_degrees())
    metrics.update(structure_log)
    save_json(metrics, out / "metrics.json")
    print(f"{out}: test NLL {metrics['nll_test']:.4f} nats/row")


if __name__ == "__main__":
    main()
