"""Per-column stacking of autoregressive components (PLAN.md P4).

Components that share one generation order can be mixed column by column and the result
is still a normalized autoregressive density:

    p(x_j | x_<j) = sum_r w[j, r] * p_r(x_j | x_{C_r(j)}),   w[j] on the simplex.

The weights are fit on held-out rows (the validation split), never on the rows the
components were trained on: on training rows the component that overfits most would win.
"""

from __future__ import annotations

import numpy as np
import torch

from tabstruct.models.masked_transformer import MaskedTabularTransformer

STACK_MODES = ("soft", "hard", "pick")


def fit_stack_weights(
    nll: np.ndarray, mode: str = "soft", max_iter: int = 5000, tol: float = 1e-10
) -> np.ndarray:
    """Weights [d, R] from the held-out per-column NLL of R components, `nll` [R, N, d].

    soft: per column, the simplex weights maximizing the held-out likelihood of the
          mixture (EM from uniform weights; the problem is concave, so EM reaches the
          global optimum).
    hard: per column, all weight on the component with the lowest mean NLL.
    pick: all weight, in every column, on the component with the lowest total NLL.
    Ties go to the first component.
    """
    if mode not in STACK_MODES:
        raise ValueError(f"mode must be one of {STACK_MODES}, got {mode!r}")
    nll = np.asarray(nll, dtype=np.float64)
    if nll.ndim != 3:
        raise ValueError(f"nll must be [R, N, d], got shape {nll.shape}")
    n_components, _, d = nll.shape
    if mode == "pick":
        weights = np.zeros((d, n_components))
        weights[:, int(np.argmin(nll.sum(2).mean(1)))] = 1.0
        return weights
    if mode == "hard":
        weights = np.zeros((d, n_components))
        weights[np.arange(d), np.argmin(nll.mean(1), axis=0)] = 1.0
        return weights

    log_p = -nll.transpose(1, 2, 0)  # [N, d, R]
    p = np.exp(log_p - log_p.max(-1, keepdims=True))  # row-wise scaling leaves EM unchanged
    weights = np.full((d, n_components), 1.0 / n_components)
    for _ in range(max_iter):
        resp = p * weights
        resp /= resp.sum(-1, keepdims=True)
        updated = resp.mean(0)
        delta = np.abs(updated - weights).max()
        weights = updated
        if delta < tol:
            break
    return weights / weights.sum(1, keepdims=True)


def stack_nll(nll: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Per-column NLL [N, d] of the stack, from component NLL [R, N, d] and weights [d, R]."""
    nll = np.asarray(nll, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    if weights.shape != (nll.shape[2], nll.shape[0]):
        raise ValueError(f"weights must be [d, R] = {(nll.shape[2], nll.shape[0])}, got {weights.shape}")
    if (weights < 0).any() or not np.allclose(weights.sum(1), 1.0):
        raise ValueError("each column's weights must lie on the simplex")
    with np.errstate(divide="ignore"):  # log(0) = -inf drops a zero-weight component
        log_terms = -nll.transpose(1, 2, 0) + np.log(weights)[None]  # [N, d, R]
    top = log_terms.max(-1, keepdims=True)
    return -(top[..., 0] + np.log(np.exp(log_terms - top).sum(-1)))


@torch.no_grad()
def sample_stack(
    models: list[MaskedTabularTransformer],
    attn_masks: list[torch.Tensor],
    weights: torch.Tensor,
    n: int,
    generator: torch.Generator,
    batch_size: int = 4096,
) -> torch.Tensor:
    """Sample n rows [n, d] in position order from the stack with `weights` [d, R].

    Column j is drawn from the mixed conditional sum_r w[j, r] p_r(. | x_C_r(j)).
    Components with zero weight in a column are not evaluated, so one-hot weights
    reproduce `ancestral_sample` of the chosen component. All models and `generator`
    must live on one device; all models must share the column order.
    """
    if len(models) != len(attn_masks) or weights.shape != (len(models[0].cardinalities), len(models)):
        raise ValueError("need one mask per model and weights of shape [d, R]")
    if any(m.cardinalities != models[0].cardinalities for m in models):
        raise ValueError("components must share the column order and cardinalities")
    was_training = [m.training for m in models]
    for m in models:
        m.eval()
    device = next(models[0].parameters()).device
    d = len(models[0].cardinalities)
    out = torch.empty(n, d, dtype=torch.long, device=device)
    for start in range(0, n, batch_size):
        x = torch.zeros(min(batch_size, n - start), d, dtype=torch.long, device=device)
        for j in range(d):
            probs = None
            for r, (model, mask) in enumerate(zip(models, attn_masks)):
                w = float(weights[j, r])
                if w == 0.0:
                    continue
                p = torch.softmax(model(x, mask)[j], dim=-1)
                probs = p if w == 1.0 else (w * p if probs is None else probs + w * p)
            x[:, j] = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        out[start : start + len(x)] = x
    for m, training in zip(models, was_training):
        m.train(training)
    return out
