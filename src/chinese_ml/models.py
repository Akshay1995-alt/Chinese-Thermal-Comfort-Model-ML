"""LightGBM regressor factory (paper Section 3.1: gradient-boosted trees, native categorical / NaN handling)."""

import lightgbm as lgb

from .config import SEED

DEFAULT_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
}


def make_regressor(params: dict | None = None, seed: int = SEED, n_jobs: int = 8) -> lgb.LGBMRegressor:
    merged = {**DEFAULT_PARAMS, **(params or {})}
    return lgb.LGBMRegressor(subsample_freq=1, random_state=seed, n_jobs=n_jobs, verbose=-1, **merged)
