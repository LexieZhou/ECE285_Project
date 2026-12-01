"""TVAE baseline (SDV `TVAESynthesizer`) on the discretized table, default hyperparameters.

Requires the `baselines` extra: pip install -e ".[baselines]".
"""

from __future__ import annotations

import random

import numpy as np
import pandas as pd


class TVAEGenerator:
    def __init__(self, epochs: int = 300, seed: int = 0):
        self.epochs = epochs
        self.seed = seed

    def fit(self, train: pd.DataFrame, cardinalities: list[int]) -> TVAEGenerator:
        if len(cardinalities) != train.shape[1]:
            raise ValueError("cardinalities must have one entry per training column")
        if train.empty:
            raise ValueError("TVAE requires at least one training row")
        if self.epochs < 1:
            raise ValueError("epochs must be positive")
        x = train.to_numpy(dtype=np.int64)
        for j, card in enumerate(cardinalities):
            if np.any((x[:, j] < 0) | (x[:, j] >= card)):
                raise ValueError(f"training data contains an invalid category in {train.columns[j]!r}")

        # Treat integer codes as nominal categories; otherwise SDV may interpret a code
        # such as 9 as numerically larger than code 2 and model a false ordering.
        self.columns = list(train.columns)
        self.cardinalities = list(cardinalities)
        self.code_to_value = {str(i): i for card in cardinalities for i in range(card)}
        self.value_train = train.astype(str)
        try:
            from sdv.metadata import Metadata
            from sdv.single_table import TVAESynthesizer

            metadata = Metadata.detect_from_dataframe(data=self.value_train)
            for column in self.columns:
                metadata.update_column(column_name=column, sdtype="categorical")
        except ImportError:
            # Compatibility with earlier SDV 1.x releases.
            from sdv.metadata import SingleTableMetadata
            from sdv.single_table import TVAESynthesizer

            metadata = SingleTableMetadata()
            metadata.detect_from_dataframe(data=self.value_train)
            for column in self.columns:
                metadata.update_column(column_name=column, sdtype="categorical")

        self.synthesizer = TVAESynthesizer(metadata, epochs=self.epochs)
        self._seed_everything(self.seed)
        self.synthesizer.fit(self.value_train)
        return self

    def sample(self, n: int, seed: int) -> pd.DataFrame:
        if not hasattr(self, "synthesizer"):
            raise RuntimeError("fit must be called before sample")
        if n < 0:
            raise ValueError("n must be non-negative")
        self._seed_everything(seed)
        sampled = self.synthesizer.sample(num_rows=n)
        result = pd.DataFrame(index=sampled.index)
        for j, column in enumerate(self.columns):
            values = sampled[column].astype(str)
            codes = values.map(self.code_to_value)
            if codes.isna().any():
                unseen = sorted(values[codes.isna()].unique())[:5]
                raise ValueError(f"TVAE generated unknown codes for {column!r}: {unseen}")
            if (codes >= self.cardinalities[j]).any():
                raise ValueError(f"TVAE generated an out-of-range code for {column!r}")
            result[column] = codes.astype(np.int64)
        return result[self.columns]

    @staticmethod
    def _seed_everything(seed: int) -> None:
        random.seed(seed)
        np.random.seed(seed)
        try:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except ImportError:
            pass
