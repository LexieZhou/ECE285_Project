"""Stacks built from saved component runs, and the `_init<k>` ensemble-control variants."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from tabstruct.data.splits import DataSplits
from tabstruct.stack_runs import build_stack, check_components, load_component, load_component_model
from tabstruct.train import (
    build_graph,
    fit_and_evaluate,
    hparam_candidates,
    is_neural,
    per_column_nll,
    split_init,
)
from tabstruct.utils import deep_update, load_config, save_json, save_yaml

ROOT = Path(__file__).resolve().parents[1]
CFG = deep_update(
    load_config(ROOT / "configs/default.yaml"),
    {
        "model": {"dim": 16, "n_heads": 2, "n_layers": 1},
        "train": {"device": "cpu", "max_epochs": 30, "patience": 5, "hparam_grid": None},
    },
)


def chain_table(n: int, seed: int) -> pd.DataFrame:
    """x0 -> x1 -> x2 with strong dependence; x3 independent."""
    rng = np.random.default_rng(seed)
    x0 = rng.integers(0, 3, n)
    x1 = np.where(rng.random(n) < 0.9, x0, rng.integers(0, 3, n))
    x2 = np.where(rng.random(n) < 0.9, x1, rng.integers(0, 3, n))
    return pd.DataFrame({"a": x0, "b": x1, "c": x2, "d": rng.integers(0, 2, n)})


@pytest.fixture(scope="module")
def splits() -> DataSplits:
    return DataSplits(
        train=chain_table(300, 1), val=chain_table(200, 2), test=chain_table(400, 3),
        reference=chain_table(10, 4), columns=list("abcd"), cardinalities=[3, 3, 3, 2],
    )


def run_variant(root: Path, variant: str, splits: DataSplits, seed: int = 0) -> Path:
    """What `train.main` does for one run, on in-memory splits."""
    out = root / variant / f"seed{seed}"
    out.mkdir(parents=True)
    base, _ = split_init(variant)
    graph = build_graph(base, splits, CFG, np.random.default_rng(seed))
    save_yaml(CFG, out / "config.yaml")
    save_json(graph.to_dict(), out / "graph.json")
    save_json(fit_and_evaluate(variant, splits, graph, CFG, out, seed), out / "metrics.json")
    return out


@pytest.fixture(scope="module")
def runs(tmp_path_factory, splits) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("stage5")
    return {v: run_variant(root, v, splits) for v in ("marginal", "bn", "full_prefix", "full_prefix_init1")}


def test_split_init():
    assert split_init("full_prefix_init1") == ("full_prefix", 1)
    assert split_init("random_dag_3_init12") == ("random_dag_3", 12)
    assert split_init("bn_val") == ("bn_val", 0)
    assert is_neural("bn_val_init1") and not is_neural("bn_cpt_init1")


def test_runs_save_validation_nll_and_model(runs, splits):
    for path in runs.values():
        val = np.load(path / "val_per_column_nll.npy")
        assert val.shape == (len(splits.val), 4)
        metrics = json.loads((path / "metrics.json").read_text())
        assert np.isclose(val.sum(1).mean(), metrics["nll_val"])
        assert (path / "model.pt").exists()


def test_init_variant_differs_only_in_initialization(runs):
    base, other = load_component(runs["full_prefix"]), load_component(runs["full_prefix_init1"])
    assert other.graph.order == base.graph.order and other.graph.parents == base.graph.parents
    assert other.metrics["hparams"] == base.metrics["hparams"]
    assert other.metrics["n_params"] == base.metrics["n_params"]
    assert other.metrics["init"] == 1 and "init" not in base.metrics
    assert not np.allclose(other.nll["test"], base.nll["test"])  # a different model
    assert abs(other.metrics["nll_test"] - base.metrics["nll_test"]) < 0.2  # of the same quality


def test_init_variant_is_rejected_for_non_transformer_variants(splits, tmp_path):
    graph = build_graph("bn_cpt", splits, CFG, np.random.default_rng(0))
    with pytest.raises(ValueError):
        fit_and_evaluate("bn_cpt_init1", splits, graph, CFG, tmp_path, seed=0)


def test_init_variant_reuses_the_base_selection(tmp_path):
    cfg = deep_update(CFG, {"train": {"hparam_grid": {"lr": [1e-3, 3e-4]}, "hparam_seed": 0}})
    out = tmp_path / "full_prefix_init1" / "seed0"
    with pytest.raises(FileNotFoundError):  # the base variant has not selected yet
        hparam_candidates(cfg, 0, out, base_variant="full_prefix")
    source = tmp_path / "full_prefix" / "seed0"
    source.mkdir(parents=True)
    chosen = {"lr": 3e-4, "weight_decay": 0.0, "dropout": 0.1}
    save_json({"hparams_from": "search", "hparams": chosen}, source / "metrics.json")
    # Also at the hparam seed: the copy never searches on its own.
    for seed in (0, 3):
        candidates, source_label = hparam_candidates(
            cfg, seed, tmp_path / "full_prefix_init1" / f"seed{seed}", base_variant="full_prefix"
        )
        assert candidates == [chosen] and source_label == "full_prefix/seed0"
    assert hparam_candidates(cfg, 0, source)[1] == "search"


def test_saved_model_reproduces_the_saved_nll(runs, splits):
    for variant in ("bn", "full_prefix_init1"):
        component = load_component(runs[variant])
        model, mask = load_component_model(component, splits.cardinalities, torch.device("cpu"))
        x = torch.as_tensor(splits.test.to_numpy()[:, component.graph.order])
        assert np.allclose(per_column_nll(model, x, mask), component.nll["test"], atol=1e-5)


@pytest.mark.parametrize("mode", ["soft", "hard", "pick"])
def test_build_stack_writes_a_complete_run(runs, splits, tmp_path, mode):
    components = [load_component(runs[v]) for v in ("bn", "full_prefix")]
    metrics = build_stack("stack", components, mode, splits, CFG, tmp_path / "stack" / "seed0", seed=0)
    out = tmp_path / "stack" / "seed0"
    assert json.loads((out / "metrics.json").read_text())["nll_test"] == metrics["nll_test"]

    for split, name in (("train", "train_per_column_nll.npy"), ("val", "val_per_column_nll.npy"),
                        ("test", "per_column_nll.npy")):
        nll = np.load(out / name)
        assert nll.shape == (len(getattr(splits, split)), 4)
        assert np.isclose(nll.sum(1).mean(), metrics[f"nll_{split}"], atol=1e-5)
    # Weights are fit on validation rows: there the stack is at least as good as each
    # component (column by column for soft and hard, in total for pick).
    assert metrics["nll_val"] <= min(metrics["component_nll_val"].values()) + 1e-5
    assert metrics["stack_fit_split"] == "val" and metrics["stack_mode"] == mode
    assert metrics["stack_components"] == ["bn", "full_prefix"]
    assert metrics["n_params"] == sum(c.metrics["n_params"] for c in components)
    weights = np.array(list(metrics["stack_weights"].values()))
    assert weights.shape == (4, 2) and np.allclose(weights.sum(1), 1.0)
    if mode != "soft":
        assert set(np.unique(weights)) <= {0.0, 1.0}

    graph = json.loads((out / "graph.json").read_text())
    assert graph["order"] == components[0].graph.order
    for j in range(4):
        used = [c.graph.parents[j] for r, c in enumerate(components) if weights[j, r] > 0]
        assert graph["parents"][j] == sorted(set().union(*used))

    samples = pd.read_csv(out / "samples.csv")
    assert list(samples.columns) == splits.columns and len(samples) == len(splits.train)
    for col, card in zip(splits.columns, splits.cardinalities):
        assert samples[col].between(0, card - 1).all()
    assert (samples["a"] == samples["b"]).mean() > 0.7  # the chain survives stacking


def test_stack_of_a_good_and_a_bad_component_ignores_the_bad_one(runs, splits, tmp_path):
    components = [load_component(runs[v]) for v in ("marginal", "bn")]
    metrics = build_stack("stack", components, "soft", splits, CFG, tmp_path / "s", seed=0)
    assert metrics["nll_test"] < metrics["component_nll_test"]["marginal"] - 0.5
    assert metrics["nll_test"] < metrics["component_nll_test"]["bn"] + 0.02


def test_components_must_share_the_order_and_be_complete(runs, tmp_path):
    a, b = load_component(runs["bn"]), load_component(runs["full_prefix"])
    reordered = dataclasses.replace(b, graph=dataclasses.replace(b.graph, order=b.graph.order[::-1]))
    with pytest.raises(ValueError, match="different column orders"):
        check_components([a, reordered])
    (tmp_path / "metrics.json").write_text("{}")  # a run from before P4: no val NLL, no model
    with pytest.raises(FileNotFoundError, match="val_per_column_nll.npy"):
        load_component(tmp_path)
