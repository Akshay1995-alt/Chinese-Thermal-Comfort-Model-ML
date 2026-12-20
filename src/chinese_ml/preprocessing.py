"""Policy-dependent model matrices (paper Section 3.2: policies A / B / C for mean radiant temperature).

A  rule-based imputation: MRT keeps its Ta fallback, missing demographics take the JOS3 defaults.
B  NaN-native: MRT is set to NaN where it is only a fallback of Ta, all other gaps stay NaN.
C  measured-only: rows with a fallback MRT are dropped, remaining gaps stay NaN.
"""

import numpy as np
import pandas as pd

from .config import CATEGORICAL_FEATURES, DEMOGRAPHIC_DEFAULTS, NUMERIC_FEATURES, TARGET

POLICIES = {"A": "Impute (MRT->Ta)", "B": "Keep null MRT", "C": "Measured-only"}
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def _as_category(series: pd.Series, categories) -> pd.Categorical:
    return pd.Categorical(series.astype(object), categories=categories)


def prepare(df: pd.DataFrame, policy: str):
    """Return (X, y, kept_index) for a missingness policy; categorical columns use fixed category sets."""
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}")

    data = df.copy()
    data["quality_class"] = data["quality_class"].map({0: "Class I", 1: "Class II", 2: "Class III"})
    categories = {c: set(data[c].dropna().astype(str)) for c in CATEGORICAL_FEATURES}
    if "gender" in categories:
        categories["gender"].add(DEMOGRAPHIC_DEFAULTS["gender"])   # policy A may add this value
    categories = {c: sorted(values) for c, values in categories.items()}

    if policy == "A":
        for col, value in DEMOGRAPHIC_DEFAULTS.items():
            data[col] = data[col].fillna(value)
    elif policy == "B":
        data.loc[data["mrt_fallback"] == 1, "mean_radiant_temperature"] = np.nan
    else:
        data = data[data["mrt_fallback"] == 0]

    X = data[FEATURES].copy()
    for col in NUMERIC_FEATURES:
        X[col] = X[col].astype(float)
    for col in CATEGORICAL_FEATURES:
        X[col] = _as_category(X[col], categories[col])
    y = data[TARGET].astype(float)
    return X, y, data.index
