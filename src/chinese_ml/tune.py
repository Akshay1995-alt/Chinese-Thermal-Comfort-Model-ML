"""Inner Bayesian (Optuna / TPE) hyper-parameter search for the LightGBM regressor."""

import numpy as np
import optuna
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold

from .config import SEED
from .models import make_regressor

optuna.logging.set_verbosity(optuna.logging.WARNING)


def tune_lgbm(X, y, n_trials: int = 12, inner_folds: int = 3, seed: int = SEED) -> dict:
    """Minimise inner-CV RMSE; returns the best parameter dict."""
    splits = list(KFold(n_splits=inner_folds, shuffle=True, random_state=seed).split(X))

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 150, 600),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 16, 128, log=True),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 80),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
        }
        errors = []
        for train_idx, valid_idx in splits:
            model = make_regressor(params, seed=seed).fit(X.iloc[train_idx], y.iloc[train_idx])
            errors.append(np.sqrt(mean_squared_error(y.iloc[valid_idx], model.predict(X.iloc[valid_idx]))))
        return float(np.mean(errors))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params
