"""SMOTE-style unsupervised generator: interpolate a row with one of its k nearest
neighbours (one-hot space); each column takes either endpoint's value."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors


class SMOTEGenerator:
    def __init__(self, k: int = 5):
        self.k = k

    def fit(self, train: pd.DataFrame, cardinalities: list[int]) -> SMOTEGenerator:
        if len(train) < 2:
            raise ValueError("SMOTE-style sampling requires at least two training rows")
        if len(cardinalities) != train.shape[1]:
            raise ValueError("cardinalities must have one entry per training column")
        if self.k < 1:
            raise ValueError("k must be positive")
        x = train.to_numpy(dtype=np.int64)
        if any(np.any((x[:, j] < 0) | (x[:, j] >= card))
               for j, card in enumerate(cardinalities)):
            raise ValueError("training data contains a code outside its column cardinality")
        self.train = train.reset_index(drop=True).copy()
        self.columns = list(train.columns)
        self.k_eff = min(self.k, len(train) - 1)
        # With one active category per column, cosine one-hot distance equals the
        # fraction of categorical columns that disagree (Hamming distance).
        self.neighbors = NearestNeighbors(
            n_neighbors=self.k_eff + 1, metric="hamming", algorithm="brute", n_jobs=1
        ).fit(x)
        nearest = self.neighbors.kneighbors(x, return_distance=False)
        self.neighbors_index = np.empty((len(x), self.k_eff), dtype=np.int64)
        for row, candidates in enumerate(nearest):
            other_rows = candidates[candidates != row]
            if len(other_rows) < self.k_eff:
                raise RuntimeError("nearest-neighbor search did not return enough non-self rows")
            self.neighbors_index[row] = other_rows[: self.k_eff]
        return self

    def sample(self, n: int, seed: int) -> pd.DataFrame:
        if not hasattr(self, "train"):
            raise RuntimeError("fit must be called before sample")
        if n < 0:
            raise ValueError("n must be non-negative")
        rng = np.random.default_rng(seed)
        anchors = rng.integers(0, len(self.train), size=n)
        partner_slots = rng.integers(0, self.k_eff, size=n)
        partners = self.neighbors_index[anchors, partner_slots]
        x = self.train.to_numpy(dtype=np.int64)
        choose_partner = rng.random((n, x.shape[1])) < 0.5
        rows = x[anchors].copy()
        rows[choose_partner] = x[partners[:, None], np.arange(x.shape[1])[None, :]][choose_partner]
        return pd.DataFrame(rows, columns=self.columns)
