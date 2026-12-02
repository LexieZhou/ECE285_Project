"""Bayesian-network structure learning on the training split (pgmpy)."""

from __future__ import annotations

from collections.abc import Sequence

import networkx as nx
import pandas as pd

from tabstruct.structure.graphs import Graph

STRUCTURE_SCORES = ("bic", "aic", "bdeu", "k2")


def learn_bn(
    train: pd.DataFrame,
    max_indegree: int = 3,
    score: str = "bic",
    equivalent_sample_size: float = 10.0,
    order: Sequence[int] | None = None,
    name: str = "bn",
) -> Graph:
    """Hill-climbing structure search on integer-coded `train`.

    `score` is the structure score: "bic" (the Stage 1 `bn`), "aic", "bdeu" (with
    `equivalent_sample_size`) or "k2". With `order` (original column indices), edges may
    only go from earlier to later columns in that order, and the returned Graph uses
    exactly that order; otherwise its order is a topological order of the learned DAG.
    """
    from pgmpy.causal_discovery import HillClimbSearch

    if score not in STRUCTURE_SCORES:
        raise ValueError(f"score must be one of {STRUCTURE_SCORES}, got {score!r}")
    d = train.shape[1]
    if score == "bic" and order is None:
        # The original Stage 1 path, unchanged so existing `bn` graphs stay identical.
        # Positional column names, so the learned edges are original column indices.
        data = train.set_axis(range(d), axis=1)
        search = HillClimbSearch(
            scoring_method="bic-d",  # explicit: integer codes must not be read as continuous
            max_indegree=max_indegree,
            return_type="dag",
            show_progress=False,
        )
        dag = search.fit(data).causal_graph_
        return graph_from_dag(list(dag.edges()), d, name=name)

    from pgmpy.causal_discovery import ExpertKnowledge
    from pgmpy.structure_score import AIC, K2, BDeu

    # String labels: pgmpy 1.1's expert knowledge fails on integer column labels.
    labels = [f"c{i}" for i in range(d)]
    data = train.set_axis(labels, axis=1)
    scoring = {
        "bic": lambda: "bic-d",
        "aic": lambda: AIC(data),
        "bdeu": lambda: BDeu(data, equivalent_sample_size=equivalent_sample_size),
        "k2": lambda: K2(data),
    }[score]()
    knowledge = None
    if order is not None:
        if sorted(order) != list(range(d)):
            raise ValueError(f"order must be a permutation of 0..{d - 1}")
        knowledge = ExpertKnowledge(temporal_order=[[labels[c]] for c in order])
    search = HillClimbSearch(
        scoring_method=scoring,
        max_indegree=max_indegree,
        expert_knowledge=knowledge,
        return_type="dag",
        show_progress=False,
    )
    dag = search.fit(data).causal_graph_
    edges = [(int(u[1:]), int(v[1:])) for u, v in dag.edges()]
    if order is None:
        return graph_from_dag(edges, d, name=name)
    return graph_in_order(edges, order, name=name)


def graph_from_dag(edges: list[tuple[int, int]], d: int, name: str) -> Graph:
    """Convert a DAG over original column indices into position space via a topological
    order (used for both learned and true DAGs)."""
    dag = nx.DiGraph()
    dag.add_nodes_from(range(d))
    dag.add_edges_from(edges)
    if dag.number_of_nodes() != d:
        raise ValueError(f"edges reference columns outside 0..{d - 1}: {edges}")
    if not nx.is_directed_acyclic_graph(dag):
        raise ValueError(f"{name}: edges contain a cycle")
    # Ties broken by original column index, so the order is deterministic.
    order = list(nx.lexicographical_topological_sort(dag))
    position = {col: j for j, col in enumerate(order)}
    parents = [sorted(position[p] for p in dag.predecessors(col)) for col in order]
    return Graph(order=order, parents=parents, name=name)


def graph_in_order(edges: list[tuple[int, int]], order: Sequence[int], name: str) -> Graph:
    """Edges over original column indices -> Graph in the given `order`; every edge must
    go from an earlier to a later column of `order`."""
    position = {col: j for j, col in enumerate(order)}
    parents: list[list[int]] = [[] for _ in order]
    for u, v in edges:
        if position[u] >= position[v]:
            raise ValueError(f"{name}: edge {u} -> {v} goes against the given order")
        parents[position[v]].append(position[u])
    return Graph(order=list(order), parents=[sorted(p) for p in parents], name=name)
