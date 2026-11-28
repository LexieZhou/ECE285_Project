"""Support-Conditioned Structural Attention (SCSA).

p(x_j | x_<j) = sum_r pi_{j,r} p_r(x_j | x_{C_r(j)}), r in {BN parents, full prefix,
marginal}. Components share one backbone and differ only in masks; the gate sees
u_j = [log(1 + s_{j,BN}), log(1 + s_{j,full})]. Train with leave-one-out support.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from tabstruct.eval.nll import SUPPORT_BUCKETS, bucket_index
from tabstruct.models.masked_transformer import MaskedTabularTransformer
from tabstruct.models.masks import build_attention_mask

COMPONENTS = ("bn", "full_prefix", "marginal")


def gate_by_bucket(weights: np.ndarray, support: np.ndarray) -> dict[str, dict[str, object]]:
    """Mean gate weights per support bucket.

    `weights` [N, d, 3] (components in COMPONENTS order), `support` [N, d] -> {bucket:
    {"cells": count, "mean": {component: mean weight} or None if the bucket is empty}}.
    """
    bucket = bucket_index(support.ravel())
    flat = weights.reshape(-1, weights.shape[-1])
    out: dict[str, dict[str, object]] = {}
    for i, name in enumerate(SUPPORT_BUCKETS):
        cells = flat[bucket == i]
        mean = dict(zip(COMPONENTS, cells.mean(0).tolist())) if len(cells) else None
        out[name] = {"cells": int(len(cells)), "mean": mean}
    return out


class SCSA(nn.Module):
    def __init__(
        self,
        backbone: MaskedTabularTransformer,
        bn_parents: list[list[int]],
        gate_hidden: int = 16,
        variant: str = "scsa",
        support_threshold: int = 20,
    ) -> None:
        super().__init__()
        if variant not in {
            "scsa", "scsa_const_gate", "scsa_two_comp",
            "scsa_hard_backoff", "scsa_no_loo",
        }:
            raise ValueError(f"unknown SCSA variant: {variant}")
        self.backbone = backbone
        self.variant = variant
        self.support_threshold = support_threshold
        d = len(bn_parents)
        prefix = [list(range(j)) for j in range(d)]
        marginal = [[] for _ in range(d)]
        self.register_buffer("mask_bn", build_attention_mask(bn_parents), persistent=False)
        self.register_buffer("mask_full", build_attention_mask(prefix), persistent=False)
        self.register_buffer("mask_marginal", build_attention_mask(marginal), persistent=False)
        n_outputs = 2 if variant == "scsa_two_comp" else 3
        self.gate = (
            nn.Identity()
            if variant == "scsa_hard_backoff"
            else nn.Sequential(
                nn.Linear(backbone.query_col_embed.embedding_dim + 2, gate_hidden),
                nn.GELU(),
                nn.Linear(gate_hidden, n_outputs),
            )
        )

    def _gate_weights(
        self, support_bn: torch.Tensor, support_full: torch.Tensor
    ) -> torch.Tensor:
        batch, d = support_bn.shape
        if self.variant == "scsa_hard_backoff":
            use_full = support_full >= self.support_threshold
            use_bn = (~use_full) & (support_bn >= self.support_threshold)
            weights = torch.zeros(batch, d, 3, device=support_bn.device)
            weights[..., 0] = use_bn.to(weights.dtype)
            weights[..., 1] = use_full.to(weights.dtype)
            weights[..., 2] = (~(use_bn | use_full)).to(weights.dtype)
            return weights

        features = torch.stack(
            [torch.log1p(support_bn.float()), torch.log1p(support_full.float())],
            dim=-1,
        )
        if self.variant == "scsa_const_gate":
            features = torch.zeros_like(features)
        col = self.backbone.query_col_embed.weight.unsqueeze(0).expand(batch, -1, -1)
        logits = self.gate(torch.cat([col, features], dim=-1))
        weights = F.softmax(logits, dim=-1)
        if self.variant == "scsa_two_comp":
            weights = torch.cat([weights, torch.zeros_like(weights[..., :1])], dim=-1)
        return weights

    def predictive_logits(
        self,
        x: torch.Tensor,
        support_bn: torch.Tensor,
        support_full: torch.Tensor,
        column: int,
    ) -> torch.Tensor:
        """Return SCSA's categorical mixture logits for one target column."""
        weights = self._gate_weights(support_bn, support_full)
        component_logits = torch.stack(
            [
                self.backbone(x, mask)[column]
                for mask in (self.mask_bn, self.mask_full, self.mask_marginal)
            ],
            dim=-1,
        )
        component_log_probs = F.log_softmax(component_logits, dim=1)
        log_weights = torch.log(weights[:, column, :].clamp_min(1e-12)).unsqueeze(1)
        return torch.logsumexp(component_log_probs + log_weights, dim=-1)

    def forward(
        self, x: torch.Tensor, support_bn: torch.Tensor, support_full: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (mixture log-prob [B, d], per-component log-probs [B, d, 3],
        gate weights pi [B, d, 3])."""
        log_probs = torch.stack(
            [
                self.backbone.log_prob(x, self.mask_bn),
                self.backbone.log_prob(x, self.mask_full),
                self.backbone.log_prob(x, self.mask_marginal),
            ],
            dim=-1,
        )
        weights = self._gate_weights(support_bn, support_full)
        mixture = torch.logsumexp(log_probs + torch.log(weights.clamp_min(1e-12)), dim=-1)
        return mixture, log_probs, weights
