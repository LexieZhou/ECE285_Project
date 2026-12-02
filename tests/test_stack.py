"""Per-column stacking: weights, density and sampling (PLAN.md P4)."""

import itertools

import numpy as np
import pytest
import torch

from tabstruct.models.masked_transformer import MaskedTabularTransformer
from tabstruct.models.masks import build_attention_mask
from tabstruct.models.sampler import ancestral_sample
from tabstruct.models.stack import fit_stack_weights, sample_stack, stack_nll

CARDS = [2, 3, 2]
SPARSE = [[], [0], [1]]
FULL = [[], [0], [0, 1]]


def peaked_model(seed: int) -> MaskedTabularTransformer:
    torch.manual_seed(seed)
    model = MaskedTabularTransformer(CARDS, dim=16, n_heads=2, n_layers=2, dropout=0.0)
    with torch.no_grad():
        for head in model.heads:
            head.weight.mul_(10)
    return model.eval()


def random_nll(n_components: int, n: int, d: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed).gamma(2.0, 0.5, size=(n_components, n, d))


def test_soft_weights_are_on_the_simplex_and_never_worse_than_a_component():
    nll = random_nll(3, 400, 5, seed=0)
    weights = fit_stack_weights(nll, "soft")
    assert weights.shape == (5, 3)
    assert (weights >= 0).all() and np.allclose(weights.sum(1), 1.0)
    stacked = stack_nll(nll, weights).mean(0)
    # A vertex of the simplex is one component, so the optimum is at least as good as each.
    assert (stacked <= nll.mean(1).min(0) + 1e-9).all()
    # And it is the optimum: no perturbation inside the simplex improves the fit.
    rng = np.random.default_rng(1)
    for _ in range(50):
        other = 0.9 * weights + 0.1 * rng.dirichlet(np.ones(3), size=5)
        assert (stack_nll(nll, other).mean(0) >= stacked - 1e-9).all()


def test_soft_weights_recover_a_known_mixture():
    rng = np.random.default_rng(0)
    p = np.array([[0.9, 0.1], [0.2, 0.8]])  # two components over a binary column
    x = rng.choice(2, size=20_000, p=0.3 * p[0] + 0.7 * p[1])
    nll = -np.log(p[:, x])[:, :, None]  # [R, N, 1]
    weights = fit_stack_weights(nll, "soft")
    assert np.allclose(weights[0], [0.3, 0.7], atol=0.02)


def test_a_dominated_component_gets_no_weight():
    nll = random_nll(2, 300, 4, seed=2)
    nll[1] = nll[0] + 0.5  # component 1 is worse on every cell
    assert np.allclose(fit_stack_weights(nll, "soft"), [[1.0, 0.0]] * 4, atol=1e-6)


def test_hard_and_pick_modes():
    nll = np.ones((2, 10, 3))
    nll[1, :, 0] = 0.5   # component 1 wins column 0 by 0.5
    nll[1, :, 2] = 1.2   # and loses column 2 by 0.2; total still favours component 1
    assert fit_stack_weights(nll, "hard").tolist() == [[0, 1], [1, 0], [1, 0]]
    assert fit_stack_weights(nll, "pick").tolist() == [[0, 1]] * 3
    assert np.allclose(stack_nll(nll, fit_stack_weights(nll, "hard")).mean(0), [0.5, 1.0, 1.0])
    with pytest.raises(ValueError):
        fit_stack_weights(nll, "mean")


def test_stack_nll_rejects_weights_off_the_simplex():
    nll = random_nll(2, 5, 3, seed=0)
    with pytest.raises(ValueError):
        stack_nll(nll, np.full((3, 2), 0.6))
    with pytest.raises(ValueError):
        stack_nll(nll, np.full((2, 3), 0.5))  # [R, d] instead of [d, R]


def components():
    models = [peaked_model(0), peaked_model(1)]
    masks = [build_attention_mask(SPARSE), build_attention_mask(FULL)]
    return models, masks


def test_stack_is_a_normalized_density_and_samples_follow_it():
    models, masks = components()
    weights = np.array([[1.0, 0.0], [0.3, 0.7], [0.6, 0.4]])
    cells = torch.tensor(list(itertools.product(*(range(c) for c in CARDS))))
    with torch.no_grad():
        nll = np.stack([-m.log_prob(cells, mask).numpy() for m, mask in zip(models, masks)])
    exact = np.exp(-stack_nll(nll, weights).sum(1))
    assert np.isclose(exact.sum(), 1.0, atol=1e-5)
    # The two components disagree, so this is a real mixture and not either of them.
    assert all(0.5 * np.abs(exact - np.exp(-nll[r].sum(1))).sum() > 0.05 for r in range(2))

    samples = sample_stack(models, masks, torch.as_tensor(weights), 20_000, torch.Generator().manual_seed(0))
    empirical = np.array([(samples == cell).all(1).float().mean().item() for cell in cells])
    tvd = 0.5 * np.abs(empirical - exact).sum()
    assert tvd < 0.02, tvd  # sampling noise ~0.006


def test_one_hot_weights_reproduce_the_component_sampler():
    models, masks = components()
    for r in range(2):
        weights = torch.zeros(len(CARDS), 2, dtype=torch.float64)
        weights[:, r] = 1.0
        stacked = sample_stack(models, masks, weights, 200, torch.Generator().manual_seed(3), batch_size=64)
        single = ancestral_sample(models[r], masks[r], 200, torch.Generator().manual_seed(3), batch_size=64)
        assert torch.equal(stacked, single)


def test_sample_stack_checks_shapes_and_restores_mode():
    models, masks = components()
    models[0].train()
    sample_stack(models, masks, torch.full((3, 2), 0.5), 10, torch.Generator().manual_seed(0))
    assert models[0].training and not models[1].training
    with pytest.raises(ValueError):
        sample_stack(models, masks, torch.full((2, 3), 0.5), 10, torch.Generator().manual_seed(0))
