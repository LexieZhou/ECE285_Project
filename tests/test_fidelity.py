"""Fidelity metrics: marginal TVD and TSTR (see also test_stage4_eval.py for TSTR AUC)."""

import numpy as np
import pandas as pd
import pytest

from tabstruct.eval.fidelity import tstr, tvd_marginals


def test_tvd_identical_tables_is_zero():
    rng = np.random.default_rng(0)
    real = pd.DataFrame(rng.integers(0, 3, size=(200, 4)), columns=list("abcd"))
    result = tvd_marginals(real, real.sample(frac=1.0, random_state=1))  # row order irrelevant
    assert result == {"tvd_1way": 0.0, "tvd_2way": 0.0, "tvd_mean": 0.0}


def test_tvd_hand_computed_values():
    real = pd.DataFrame({"a": [0, 0, 1, 1], "b": [0, 1, 0, 1]})
    synth = pd.DataFrame({"a": [0, 0, 0, 0], "b": [0, 0, 1, 1]})
    # 1-way: a: 0.5 * (|.5-1| + |.5-0|) = 0.5; b: identical -> 0.  Mean 0.25.
    # 2-way (a,b): real uniform over 4 cells; synth (0,0)=.5, (0,1)=.5 -> 0.5
    result = tvd_marginals(real, synth)
    assert result["tvd_1way"] == pytest.approx(0.25)
    assert result["tvd_2way"] == pytest.approx(0.5)
    assert result["tvd_mean"] == pytest.approx((0.5 + 0.0 + 0.5) / 3)


def test_tvd_counts_categories_missing_from_one_side():
    """A category present on only one side must contribute its full mass."""
    result = tvd_marginals(pd.DataFrame({"a": [0] * 10}), pd.DataFrame({"a": [1] * 10}))
    assert result["tvd_1way"] == pytest.approx(1.0)
    assert np.isnan(result["tvd_2way"])  # a single column has no pairs
    assert result["tvd_mean"] == pytest.approx(1.0)


def test_tvd_handles_unequal_sizes():
    real = pd.DataFrame({"a": [0, 1] * 500})
    synth = pd.DataFrame({"a": [0, 0, 0, 1]})
    assert tvd_marginals(real, synth)["tvd_1way"] == pytest.approx(0.25)


def test_tvd_rejects_mismatched_inputs():
    with pytest.raises(ValueError, match="identical columns"):
        tvd_marginals(pd.DataFrame({"a": [0]}), pd.DataFrame({"b": [0]}))
    with pytest.raises(ValueError, match="contain rows"):
        tvd_marginals(pd.DataFrame({"a": []}), pd.DataFrame({"a": [0]}))


def _xor_task(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    a, b = rng.integers(0, 2, n), rng.integers(0, 2, n)
    noise = rng.random(n) < 0.05
    return pd.DataFrame({"a": a, "b": b, "y": (a ^ b) ^ noise})


def test_tstr_learns_from_informative_synthetic_data():
    real_test = _xor_task(2000, 0)
    good = tstr(_xor_task(500, 1), real_test, "y", n_classes=2)
    shuffled = _xor_task(500, 2)
    shuffled["y"] = np.random.default_rng(3).permutation(shuffled["y"].to_numpy())
    bad = tstr(shuffled, real_test, "y", n_classes=2)
    assert good["tstr_accuracy"] > 0.9 and good["tstr_auc"] > 0.9
    assert bad["tstr_auc"] < 0.65
    assert good["tstr_status"] == "ok" and good["tstr_n_train"] == 500


def test_tstr_ignores_feature_categories_unseen_in_synthetic_data():
    """Test-only feature codes are encoded as all-zero blocks, not an error or a leak."""
    synth, test = _xor_task(400, 1), _xor_task(400, 2)
    test.loc[:50, "a"] = 7  # never appears in the synthetic training data
    result = tstr(synth, test, "y", n_classes=2)
    assert result["tstr_auc"] is not None and 0.0 <= result["tstr_accuracy"] <= 1.0


def test_tstr_is_deterministic_for_a_seed():
    synth, test = _xor_task(300, 1), _xor_task(500, 2)
    assert tstr(synth, test, "y", seed=4, n_classes=2) == tstr(synth, test, "y", seed=4, n_classes=2)


def test_tstr_rejects_bad_inputs():
    synth = _xor_task(50, 0)
    with pytest.raises(ValueError, match="must be a column"):
        tstr(synth, synth, "missing")
    with pytest.raises(ValueError, match="at least one predictor"):
        tstr(synth[["y"]], synth[["y"]], "y")
    with pytest.raises(ValueError, match="at least two classes"):
        tstr(synth, synth, "y", n_classes=1)
