"""SMOTE-style categorical generator."""

import numpy as np
import pandas as pd
import pytest

from tabstruct.baselines.smote import SMOTEGenerator


def _table(n: int, seed: int, d: int = 5, card: int = 4) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.integers(0, card, size=(n, d)), columns=[f"c{j}" for j in range(d)])


def test_samples_are_valid_codes_in_original_column_order():
    train = _table(80, 0)
    sample = SMOTEGenerator(k=5).fit(train, [4] * 5).sample(300, seed=1)
    assert list(sample.columns) == list(train.columns) and len(sample) == 300
    assert sample.dtypes.unique().tolist() == [np.dtype("int64")]
    assert ((sample >= 0) & (sample < 4)).all().all()


def test_every_cell_comes_from_the_anchor_or_one_of_its_neighbours():
    """Give every training row its own code so each output cell names its source row."""
    n, d = 30, 6
    train = pd.DataFrame(np.repeat(np.arange(n)[:, None], d, axis=1),
                         columns=[f"c{j}" for j in range(d)])
    generator = SMOTEGenerator(k=3).fit(train, [n] * d)
    neighbours = generator.neighbors_index
    for row in generator.sample(500, seed=2).to_numpy():
        sources = set(row.tolist())
        assert 1 <= len(sources) <= 2
        if len(sources) == 2:
            a, b = sources
            assert b in neighbours[a] or a in neighbours[b]


def test_neighbours_never_include_the_row_itself_even_with_duplicates():
    base = _table(10, 0)
    train = pd.concat([base, base, base], ignore_index=True)  # every row has two copies
    generator = SMOTEGenerator(k=4).fit(train, [4] * 5)
    rows = np.arange(len(train))[:, None]
    assert not (generator.neighbors_index == rows).any()
    assert generator.neighbors_index.shape == (30, 4)


def test_k_is_capped_by_the_number_of_other_rows():
    generator = SMOTEGenerator(k=5).fit(_table(3, 0), [4] * 5)
    assert generator.k_eff == 2
    assert len(generator.sample(10, seed=0)) == 10


def test_sampling_is_reproducible_per_seed():
    generator = SMOTEGenerator(k=5).fit(_table(50, 0), [4] * 5)
    pd.testing.assert_frame_equal(generator.sample(100, seed=3), generator.sample(100, seed=3))
    assert not generator.sample(100, seed=3).equals(generator.sample(100, seed=4))
    assert generator.sample(0, seed=0).shape == (0, 5)


def test_rejects_bad_inputs():
    with pytest.raises(ValueError, match="at least two"):
        SMOTEGenerator().fit(_table(1, 0), [4] * 5)
    with pytest.raises(ValueError, match="one entry per"):
        SMOTEGenerator().fit(_table(10, 0), [4] * 4)
    with pytest.raises(ValueError, match="outside its column cardinality"):
        SMOTEGenerator().fit(_table(10, 0), [2] * 5)
    with pytest.raises(ValueError, match="k must be positive"):
        SMOTEGenerator(k=0).fit(_table(10, 0), [4] * 5)
    with pytest.raises(RuntimeError, match="fit must be called"):
        SMOTEGenerator().sample(5, seed=0)
    with pytest.raises(ValueError, match="non-negative"):
        SMOTEGenerator().fit(_table(10, 0), [4] * 5).sample(-1, seed=0)
