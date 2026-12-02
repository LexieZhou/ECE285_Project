"""TVAE baseline (SDV `TVAESynthesizer`) on the discretized table.

SDV defaults except the batch size: SDV's default of 500 gives one gradient step per
epoch at n = 500 (300 steps in total), so TVAE would be undertrained at small n, looking
worse on fidelity and better on privacy for that reason alone. The batch size is
min(batch_size, ceil(n / min_steps_per_epoch)), so with the defaults every n <= 5000 gets
10 steps per epoch and the same total number of gradient steps.

Requires the `baselines` extra: pip install -e ".[baselines]".
"""

from __future__ import annotations

import math
import random

import numpy as np
import pandas as pd


class TVAEGenerator:
    def __init__(
        self,
        epochs: int = 300,
        seed: int = 0,
        batch_size: int = 500,
        min_steps_per_epoch: int = 10,
    ):
        self.epochs = epochs
        self.seed = seed
        self.batch_size = batch_size
        self.min_steps_per_epoch = min_steps_per_epoch

    @staticmethod
    def effective_batch_size(n: int, batch_size: int = 500, min_steps_per_epoch: int = 10) -> int:
        """Batch size giving at least `min_steps_per_epoch` steps per epoch, capped at
        `batch_size`."""
        if n < 1 or batch_size < 1 or min_steps_per_epoch < 1:
            raise ValueError("n, batch_size and min_steps_per_epoch must be positive")
        return max(1, min(batch_size, math.ceil(n / min_steps_per_epoch)))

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

        self.batch_size_used = self.effective_batch_size(
            len(train), self.batch_size, self.min_steps_per_epoch
        )
        self.synthesizer = TVAESynthesizer(
            metadata, epochs=self.epochs, batch_size=self.batch_size_used
        )
        self._seed_everything(self.seed)
        self.synthesizer.fit(self.value_train)
        return self

    def sample(self, n: int, seed: int) -> pd.DataFrame:
        if not hasattr(self, "synthesizer"):
            raise RuntimeError("fit must be called before sample")
        if n < 0:
            raise ValueError("n must be non-negative")
        self._seed_everything(seed)
        # SDV ignores the global RNGs here: on the first sample() it seeds its model with a
        # fixed constant (FIXED_RNG_SEED), so without this `seed` would have no effect.
        self.synthesizer._set_random_state(seed)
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
