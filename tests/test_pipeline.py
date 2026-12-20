import numpy as np
import pandas as pd
import pytest

from chinese_ml.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET
from chinese_ml.data import _age_to_numeric
from chinese_ml.evaluate import bootstrap_ratio, rank_agreement
from chinese_ml.preprocessing import FEATURES, prepare


def test_age_ranges_become_midpoint():
    assert _age_to_numeric("18-30") == 24
    assert _age_to_numeric("25") == 25
    assert np.isnan(_age_to_numeric(np.nan))


def make_frame():
    """Small synthetic table with the columns prepare() needs."""
    rng = np.random.default_rng(0)
    n = 40
    df = pd.DataFrame({c: rng.normal(size=n) for c in NUMERIC_FEATURES})
    for c in CATEGORICAL_FEATURES:
        df[c] = rng.choice(["x", "y"], size=n)
    df["quality_class"] = rng.integers(0, 3, size=n)
    df[TARGET] = rng.integers(-3, 4, size=n).astype(float)
    df["mrt_fallback"] = [1] * 10 + [0] * 30
    df.loc[:4, ["height_cm", "age"]] = np.nan
    df.loc[:4, "gender"] = np.nan
    return df


def test_policy_a_fills_person_data_and_keeps_all_rows():
    X, y, kept = prepare(make_frame(), "A")
    assert len(X) == 40 and list(X.columns) == FEATURES
    assert X[["height_cm", "age"]].isna().sum().sum() == 0
    assert X["gender"].isna().sum() == 0


def test_policy_b_sets_copied_mrt_to_nan():
    X, _, _ = prepare(make_frame(), "B")
    assert len(X) == 40
    assert X["mean_radiant_temperature"].isna().sum() == 10


def test_policy_c_drops_copied_mrt_rows():
    X, y, kept = prepare(make_frame(), "C")
    assert len(X) == len(y) == 30
    assert X["mean_radiant_temperature"].isna().sum() == 0


def test_unknown_policy_raises():
    with pytest.raises(ValueError):
        prepare(make_frame(), "Z")


def test_bootstrap_ratio_interval_contains_estimate():
    top = np.array([0.20, 0.21, 0.19, 0.20, 0.22])
    bottom = np.array([0.10, 0.10, 0.11, 0.09, 0.10])
    ratio, low, high = bootstrap_ratio(top, bottom, n_boot=500)
    assert low <= ratio <= high
    assert ratio == pytest.approx(2.0, rel=0.05)


def test_rank_agreement_identical_rankings():
    a = pd.Series({"x": 3.0, "y": 2.0, "z": 1.0})
    result = rank_agreement(a, a * 2, ks=(2,))
    assert result["kendall_tau_b"] == pytest.approx(1.0)
    assert result["jaccard@2"] == 1.0
