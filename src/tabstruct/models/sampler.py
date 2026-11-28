"""Ancestral sampling in generation order."""

from __future__ import annotations

import torch

from tabstruct.models.masked_transformer import MaskedTabularTransformer
from tabstruct.models.scsa import SCSA
from tabstruct.models.support import SupportTable


@torch.no_grad()
def ancestral_sample(
    model: MaskedTabularTransformer,
    attn_mask: torch.Tensor,
    n: int,
    generator: torch.Generator,
    batch_size: int = 4096,
) -> torch.Tensor:
    """Sample n rows [n, d] in position order, one column at a time.

    Columns not yet generated hold placeholder zeros; the mask guarantees position j
    only reads its parents (all < j), so the placeholders never affect a prediction.
    `generator` must live on the model's device.
    """
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    d = len(model.cardinalities)
    out = torch.empty(n, d, dtype=torch.long, device=device)
    for start in range(0, n, batch_size):
        x = torch.zeros(min(batch_size, n - start), d, dtype=torch.long, device=device)
        for j in range(d):
            probs = torch.softmax(model(x, attn_mask)[j], dim=-1)
            x[:, j] = torch.multinomial(probs, 1, generator=generator).squeeze(1)
        out[start : start + len(x)] = x
    model.train(was_training)
    return out


@torch.no_grad()
def ancestral_sample_scsa(
    model: SCSA,
    train: torch.Tensor,
    n: int,
    generator: torch.Generator,
    batch_size: int = 1024,
) -> torch.Tensor:
    """Sample rows from SCSA, updating BN and full-prefix support as columns are made."""
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    d = len(model.backbone.cardinalities)
    # Extract parents from the visible content-to-query connections in the BN mask.
    parents = [
        torch.where(model.mask_bn[d + j, :d])[0].cpu().tolist() for j in range(d)
    ]
    support_table = SupportTable(parents + [list(range(j)) for j in range(d)])
    train_np = train.detach().cpu().numpy()
    support_table.fit(train_np)
    out = torch.empty(n, d, dtype=torch.long, device=device)
    for start in range(0, n, batch_size):
        size = min(batch_size, n - start)
        x = torch.zeros(size, d, dtype=torch.long, device=device)
        for j in range(d):
            supports = support_table.counts(x.detach().cpu().numpy())
            support_bn = torch.as_tensor(supports[:, :d], device=device)
            support_full = torch.as_tensor(supports[:, d:], device=device)
            logits = model.predictive_logits(x, support_bn, support_full, j)
            x[:, j] = torch.multinomial(
                torch.softmax(logits, dim=-1), 1, generator=generator
            ).squeeze(1)
        out[start : start + size] = x
    model.train(was_training)
    return out
