"""Build a stacked run from saved component runs (PLAN.md P4).

A stack needs no training: its weights are fit on the components' saved validation NLL,
its train/test NLL follow from their saved arrays, and its samples come from their saved
models. The output directory has the layout of any other run, so the Stage 4 evaluation
and the loss-MI analysis read it like one.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

from tabstruct.data.splits import DataSplits
from tabstruct.eval.nll import summarize_nll
from tabstruct.models.masked_transformer import MaskedTabularTransformer
from tabstruct.models.masks import build_attention_mask
from tabstruct.models.stack import fit_stack_weights, sample_stack, stack_nll
from tabstruct.structure.graphs import Graph
from tabstruct.utils import resolve_device, save_json, save_yaml

NLL_FILES = {
    "train": "train_per_column_nll.npy",
    "val": "val_per_column_nll.npy",
    "test": "per_column_nll.npy",
}


@dataclass
class Component:
    """One saved run: its graph, metrics and per-column NLL [N, d] per split."""

    variant: str
    path: Path
    graph: Graph
    metrics: dict[str, Any]
    nll: dict[str, np.ndarray]


def load_component(path: Path) -> Component:
    """Read a finished run directory. Runs older than P4 have no validation NLL or model
    and must be retrained (configs/stage5.yaml)."""
    path = Path(path)
    missing = [f for f in ("metrics.json", "graph.json", "config.yaml", "model.pt", *NLL_FILES.values())
               if not (path / f).exists()]
    if missing:
        raise FileNotFoundError(f"{path}: missing {missing}; stacking needs a finished run that saved them")
    return Component(
        variant=path.parent.name,
        path=path,
        graph=Graph.from_dict(json.loads((path / "graph.json").read_text())),
        metrics=json.loads((path / "metrics.json").read_text()),
        nll={split: np.load(path / name) for split, name in NLL_FILES.items()},
    )


def load_component_model(
    component: Component, cardinalities: list[int], device: torch.device
) -> tuple[MaskedTabularTransformer, torch.Tensor]:
    """Rebuild a component's model and attention mask from its run directory.
    `cardinalities` are in original column order."""
    model_cfg = yaml.safe_load((component.path / "config.yaml").read_text())["model"]
    model = MaskedTabularTransformer(
        [cardinalities[c] for c in component.graph.order],
        dim=model_cfg["dim"],
        n_heads=model_cfg["n_heads"],
        n_layers=model_cfg["n_layers"],
        dropout=component.metrics["hparams"]["dropout"],
    )
    model.load_state_dict(torch.load(component.path / "model.pt", map_location="cpu", weights_only=True))
    return model.to(device).eval(), build_attention_mask(component.graph.parents).to(device)


def check_components(components: list[Component]) -> None:
    """Stacking is only a valid density if every component uses the same column order
    (invariant 3) and was scored on the same rows."""
    first = components[0]
    for other in components[1:]:
        if other.graph.order != first.graph.order:
            raise ValueError(
                f"{other.path} and {first.path} use different column orders; they cannot be stacked"
            )
        for split in NLL_FILES:
            if other.nll[split].shape != first.nll[split].shape:
                raise ValueError(f"{other.path}: {split} NLL shape differs from {first.path}")


def build_stack(
    variant: str,
    components: list[Component],
    mode: str,
    splits: DataSplits,
    cfg: dict[str, Any],
    out: Path,
    seed: int,
) -> dict[str, Any]:
    """Fit the stack's weights on the validation NLL of `components`, then write
    per_column_nll.npy (test), train_per_column_nll.npy, val_per_column_nll.npy,
    graph.json, samples.csv, config.yaml and metrics.json to `out`. Returns the metrics.

    Only validation rows choose the weights (invariant 4). graph.json holds, per column,
    the union of the parents of the components with nonzero weight.
    """
    check_components(components)
    order = components[0].graph.order
    names = [splits.columns[c] for c in order]
    d = len(order)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    weights = fit_stack_weights(np.stack([c.nll["val"] for c in components]), mode=mode)
    nll = {
        split: stack_nll(np.stack([c.nll[split] for c in components]), weights).astype(np.float32)
        for split in NLL_FILES
    }
    for split, name in NLL_FILES.items():
        np.save(out / name, nll[split])

    parents = [
        sorted({p for r, c in enumerate(components) if weights[j, r] > 0 for p in c.graph.parents[j]})
        for j in range(d)
    ]
    graph = Graph(order=order, parents=parents, name=variant)
    save_json(graph.to_dict(), out / "graph.json")

    device = resolve_device(cfg["train"]["device"])
    models, masks = zip(*(load_component_model(c, splits.cardinalities, device) for c in components))
    sampled = sample_stack(
        list(models), list(masks), torch.as_tensor(weights), len(splits.train),
        torch.Generator(device).manual_seed(seed),
    ).cpu().numpy()
    samples = np.empty_like(sampled)
    samples[:, order] = sampled
    pd.DataFrame(samples, columns=splits.columns).to_csv(out / "samples.csv", index=False)

    test = summarize_nll(nll["test"], names)
    component_names = [c.variant for c in components]
    metrics: dict[str, Any] = {
        "variant": variant,
        "n_train": len(splits.train),
        "n_val": len(splits.val),
        "n_test": len(splits.test),
        "d": d,
        # R separately trained models: R times the parameters of one variant (PLAN.md P4).
        "n_params": sum(c.metrics["n_params"] for c in components),
        "device": device.type,
        "stack_components": component_names,
        "stack_mode": mode,
        "stack_fit_split": "val",
        "stack_weights": {name: weights[j].tolist() for j, name in enumerate(names)},
        "stack_weight_mean": dict(zip(component_names, weights.mean(0).tolist())),
        "component_nll_val": {c.variant: float(c.nll["val"].sum(1).mean()) for c in components},
        "component_nll_test": {c.variant: float(c.nll["test"].sum(1).mean()) for c in components},
        "nll_train": float(nll["train"].sum(1).mean()),
        "nll_val": float(nll["val"].sum(1).mean()),  # in-sample for the weights
        "nll_test": test["nll"],
        "nll_test_per_column": test["per_column"],
        "hparams_from": "components",
        "structure_edges": sum(graph.in_degrees()),
    }
    true_nll = components[0].metrics.get("true_nll_test")
    if true_nll is not None:
        metrics["true_nll_test"] = true_nll
        metrics["excess_nll_test"] = test["nll"] - true_nll
    save_yaml(
        {**cfg, "run": {"variant": variant, "seed": seed, "components": [str(c.path) for c in components]}},
        out / "config.yaml",
    )
    save_json(metrics, out / "metrics.json")
    return metrics
