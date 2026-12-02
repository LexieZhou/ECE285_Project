"""Structure selection on validation likelihood (variant `bn_val`).

Stage 1 traced the learned BN's loss to full prefix to structure-learning error: at small
n, BIC drops true edges (true DAG beats full prefix, learned BN loses). `bn_val` learns
one graph per candidate structure score on the training split, all in the same column
order, and keeps the graph whose smoothed-CPT BN has the lowest validation NLL. The CPT
smoothing is itself selected on validation NLL, as in `bn_cpt`. Only train and val are
used (CLAUDE.md invariant 4); fitting a CPT takes milliseconds, so the selection costs
only the structure searches.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from tabstruct.baselines.bn_cpt import BNCPTGenerator
from tabstruct.structure.graphs import Graph
from tabstruct.structure.learn_bn import learn_bn


def cpt_val_nll(
    graph: Graph,
    train: pd.DataFrame,
    val: pd.DataFrame,
    cardinalities: list[int],
    smoothing_grid: list[dict[str, Any]],
) -> tuple[float, dict[str, Any]]:
    """Lowest validation NLL (nats/row) of a smoothed-CPT BN on `graph` over
    `smoothing_grid`, and the smoothing that achieves it."""
    best: tuple[float, dict[str, Any]] | None = None
    for smoothing in smoothing_grid:
        gen = BNCPTGenerator(graph, **smoothing).fit(train, cardinalities)
        nll = float(-gen.log_prob(val).sum(1).mean())
        if best is None or nll < best[0]:
            best = (nll, smoothing)
    assert best is not None
    return best


def select_structure(
    train: pd.DataFrame,
    val: pd.DataFrame,
    cardinalities: list[int],
    candidates: list[dict[str, Any]],
    smoothing_grid: list[dict[str, Any]],
    max_indegree: int,
    order: Sequence[int] | None = None,
    name: str = "bn_val",
) -> tuple[Graph, list[dict[str, Any]]]:
    """Graph of the candidate with the lowest validation NLL (ties: the first), and one
    record per candidate. A candidate is `{"score": ..., "equivalent_sample_size": ...}`
    as accepted by `learn_bn`; `order` constrains every candidate to one column order."""
    if not candidates:
        raise ValueError("at least one structure candidate is required")
    records, best = [], None
    for candidate in candidates:
        graph = learn_bn(
            train,
            max_indegree=max_indegree,
            score=candidate["score"],
            equivalent_sample_size=float(candidate.get("equivalent_sample_size", 10.0)),
            order=order,
            name=name,
        )
        nll_val, smoothing = cpt_val_nll(graph, train, val, cardinalities, smoothing_grid)
        records.append({**candidate, "edges": sum(graph.in_degrees()), "cpt_nll_val": nll_val,
                        "cpt_smoothing": smoothing})
        if best is None or nll_val < best[1]:
            best = (graph, nll_val, len(records) - 1)
    graph, _, index = best
    records[index]["selected"] = True
    return graph, records
