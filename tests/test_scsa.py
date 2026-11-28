"""SCSA: a valid autoregressive mixture whose column j depends only on x_{<j}, the gate
rules of each ablation, and capacity control (invariant 2)."""

import numpy as np
import pytest
import torch

from tabstruct.models.masked_transformer import MaskedTabularTransformer
from tabstruct.models.sampler import ancestral_sample_scsa
from tabstruct.models.scsa import SCSA, gate_by_bucket
from tabstruct.models.support import SupportTable

CARDS = [3, 4, 2, 5, 3]
PARENTS = [[], [0], [0, 1], [1], [2, 3]]  # positions; topological in position order
D = len(CARDS)
VARIANTS = ["scsa", "scsa_const_gate", "scsa_two_comp", "scsa_hard_backoff", "scsa_no_loo"]


def make_model(variant: str = "scsa", seed: int = 0) -> SCSA:
    torch.manual_seed(seed)
    backbone = MaskedTabularTransformer(CARDS, dim=16, n_heads=2, n_layers=2, dropout=0.0)
    return SCSA(backbone, PARENTS, gate_hidden=8, variant=variant).eval()


def random_rows(n: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.stack([torch.randint(0, c, (n,), generator=g) for c in CARDS], dim=1)


def fitted_table(train: torch.Tensor) -> SupportTable:
    return SupportTable(PARENTS + [list(range(j)) for j in range(D)]).fit(train.numpy())


def supports(table: SupportTable, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    arr = torch.as_tensor(table.counts(x.numpy()))
    return arr[:, :D], arr[:, D:]


@pytest.mark.parametrize("variant", VARIANTS)
def test_mixture_is_normalized_and_matches_forward(variant):
    model = make_model(variant)
    table = fitted_table(random_rows(40, seed=1))
    x = random_rows(32, seed=2)
    s_bn, s_full = supports(table, x)
    with torch.no_grad():
        mixture, components, weights = model(x, s_bn, s_full)
        assert mixture.shape == (32, D) and components.shape == (32, D, 3)
        assert torch.allclose(weights.sum(-1), torch.ones(32, D), atol=1e-6)
        for j in range(D):
            log_p = model.predictive_logits(x, s_bn, s_full, j)
            assert torch.allclose(log_p.logsumexp(-1), torch.zeros(32), atol=1e-5)
            assert torch.allclose(log_p.gather(1, x[:, j : j + 1]).squeeze(1), mixture[:, j], atol=1e-5)


@pytest.mark.parametrize("variant", ["scsa", "scsa_hard_backoff"])
def test_column_depends_only_on_prefix(variant):
    """Perturbing x_m for m >= j (and recomputing supports from the perturbed row) must
    not change column j's predictive distribution: masks and gate inputs both see x_{<j}."""
    model = make_model(variant)
    table = fitted_table(random_rows(60, seed=3))
    x = random_rows(64, seed=4)
    with torch.no_grad():
        base = [model.predictive_logits(x, *supports(table, x), j) for j in range(D)]
        for m, card in enumerate(CARDS):
            x_perturbed = x.clone()
            x_perturbed[:, m] = (x_perturbed[:, m] + 1) % card
            s = supports(table, x_perturbed)
            for j in range(m + 1):
                out = model.predictive_logits(x_perturbed, *s, j)
                assert torch.allclose(out, base[j], atol=1e-5), (j, m)


def test_hard_backoff_rule():
    model = SCSA(MaskedTabularTransformer([2], dim=8, n_heads=2, n_layers=1), [[]],
                 variant="scsa_hard_backoff", support_threshold=20)
    s_bn = torch.tensor([[25], [25], [3], [19]])
    s_full = torch.tensor([[20], [19], [2], [0]])
    weights = model._gate_weights(s_bn, s_full)[:, 0]
    # full if s_full >= tau, else BN if s_bn >= tau, else marginal
    expected = torch.tensor([[0.0, 1, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1]])
    assert torch.equal(weights, expected)


def test_two_comp_never_uses_marginal():
    model = make_model("scsa_two_comp")
    s = torch.randint(0, 50, (16, D))
    weights = model._gate_weights(s, s)
    assert torch.equal(weights[..., 2], torch.zeros(16, D))


def test_const_gate_ignores_support():
    model = make_model("scsa_const_gate")
    low = model._gate_weights(torch.zeros(4, D, dtype=torch.long), torch.zeros(4, D, dtype=torch.long))
    high = model._gate_weights(torch.full((4, D), 500), torch.full((4, D), 500))
    assert torch.allclose(low, high)
    assert not torch.allclose(make_model("scsa")._gate_weights(
        torch.zeros(4, D, dtype=torch.long), torch.zeros(4, D, dtype=torch.long)
    ), make_model("scsa")._gate_weights(torch.full((4, D), 500), torch.full((4, D), 500)))


@pytest.mark.parametrize("variant", VARIANTS)
def test_only_the_gate_adds_parameters(variant):
    model = make_model(variant)
    n_backbone = sum(p.numel() for p in model.backbone.parameters())
    n_gate = sum(p.numel() for p in model.gate.parameters())
    assert sum(p.numel() for p in model.parameters()) == n_backbone + n_gate
    if variant == "scsa_hard_backoff":
        assert n_gate == 0


def test_gate_by_bucket():
    # support 0 -> zero, 1 and 4 -> low, 5 and 19 -> medium, 20 -> high (fixed buckets)
    support = np.array([[0, 1], [4, 5], [19, 20]])
    weights = np.zeros((3, 2, 3))
    weights[0, 0] = [0.0, 0.0, 1.0]
    weights[0, 1] = weights[1, 0] = [0.2, 0.2, 0.6]
    weights[1, 1] = [0.5, 0.5, 0.0]
    weights[2, 0] = [0.3, 0.7, 0.0]
    weights[2, 1] = [0.0, 1.0, 0.0]
    out = gate_by_bucket(weights, support)
    assert {k: v["cells"] for k, v in out.items()} == {"zero": 1, "low": 2, "medium": 2, "high": 1}
    assert out["zero"]["mean"] == {"bn": 0.0, "full_prefix": 0.0, "marginal": 1.0}
    assert out["medium"]["mean"] == pytest.approx({"bn": 0.4, "full_prefix": 0.6, "marginal": 0.0})
    assert out["high"]["mean"] == {"bn": 0.0, "full_prefix": 1.0, "marginal": 0.0}
    empty = gate_by_bucket(weights[:1, :1], support[:1, :1])
    assert empty["high"] == {"cells": 0, "mean": None}


def test_sampler_shape_and_range():
    model = make_model("scsa")
    train = random_rows(50, seed=5)
    out = ancestral_sample_scsa(model, train, 37, torch.Generator().manual_seed(0), batch_size=16)
    assert out.shape == (37, D)
    for j, card in enumerate(CARDS):
        assert out[:, j].min() >= 0 and out[:, j].max() < card
    again = ancestral_sample_scsa(model, train, 37, torch.Generator().manual_seed(0), batch_size=16)
    assert torch.equal(out, again)
