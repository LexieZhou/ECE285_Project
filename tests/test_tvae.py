"""TVAE baseline (needs the `baselines` extra; skipped without sdv)."""

import numpy as np
import pandas as pd
import pytest

from tabstruct.baselines.tvae import TVAEGenerator

pytest.importorskip("sdv")


def _table(n: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    # Codes up to 11 in one column: as strings "10" < "2", so nominal handling matters.
    return pd.DataFrame({
        "a": rng.integers(0, 3, n), "b": rng.integers(0, 12, n), "c": rng.integers(0, 2, n),
    })


CARDS = [3, 12, 2]


@pytest.fixture(scope="module")
def fitted() -> TVAEGenerator:
    return TVAEGenerator(epochs=3, seed=0).fit(_table(), CARDS)


def test_samples_are_valid_codes_in_original_column_order(fitted):
    sample = fitted.sample(200, seed=1)
    assert list(sample.columns) == ["a", "b", "c"] and len(sample) == 200
    assert sample.dtypes.unique().tolist() == [np.dtype("int64")]
    for column, card in zip(sample.columns, CARDS):
        assert sample[column].between(0, card - 1).all()


def test_batch_size_reaches_the_synthesizer(fitted):
    # n = 60 -> ceil(60 / 10) = 6 rows per batch, 10 steps per epoch.
    assert fitted.batch_size_used == 6
    assert fitted.synthesizer._model_kwargs["batch_size"] == 6


def test_fit_and_sample_seeds_are_honoured(fitted):
    """SDV fixes its own sampling seed unless told otherwise; ours must take effect."""
    first = fitted.sample(100, seed=1)
    pd.testing.assert_frame_equal(first, fitted.sample(100, seed=1))
    assert not first.equals(fitted.sample(100, seed=2))
    refit = TVAEGenerator(epochs=3, seed=0).fit(_table(), CARDS)
    pd.testing.assert_frame_equal(first, refit.sample(100, seed=1))
    other_fit = TVAEGenerator(epochs=3, seed=1).fit(_table(), CARDS)
    assert not first.equals(other_fit.sample(100, seed=1))


def test_rejects_bad_inputs():
    with pytest.raises(ValueError, match="one entry per"):
        TVAEGenerator(epochs=1).fit(_table(), [3, 12])
    with pytest.raises(ValueError, match="invalid category"):
        TVAEGenerator(epochs=1).fit(_table(), [3, 5, 2])
    with pytest.raises(ValueError, match="epochs must be positive"):
        TVAEGenerator(epochs=0).fit(_table(), CARDS)
    with pytest.raises(RuntimeError, match="fit must be called"):
        TVAEGenerator().sample(5, seed=0)
