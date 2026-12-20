"""Policy comparison (A / B / C): shared outer 5-fold CV with inner Optuna search, RMSE on thermal sensation."""

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

from .config import REPORTS_DIR, SEED
from .data import load_clean
from .evaluate import rmse
from .models import make_regressor
from .preprocessing import POLICIES, prepare
from .tune import tune_lgbm


def run(n_outer: int = 5, inner_trials: int = 12, final_trials: int = 20) -> pd.DataFrame:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_clean()
    outer = list(KFold(n_splits=n_outer, shuffle=True, random_state=SEED).split(df))
    rows = []
    for policy, label in POLICIES.items():
        X, y, kept = prepare(df, policy)
        kept_pos = pd.Series(np.arange(len(kept)), index=kept)
        fold_rmse = []
        for fold, (tr, te) in enumerate(outer):
            # same outer splits for every policy; policy C simply loses the dropped rows
            tr_idx = kept_pos.reindex(df.index[tr]).dropna().astype(int).to_numpy()
            te_idx = kept_pos.reindex(df.index[te]).dropna().astype(int).to_numpy()
            params = tune_lgbm(X.iloc[tr_idx], y.iloc[tr_idx], n_trials=inner_trials)
            model = make_regressor(params).fit(X.iloc[tr_idx], y.iloc[tr_idx])
            fold_rmse.append(rmse(y.iloc[te_idx], model.predict(X.iloc[te_idx])))
            print(f"policy {policy} fold {fold}: RMSE={fold_rmse[-1]:.4f}", flush=True)
        best = tune_lgbm(X, y, n_trials=final_trials)
        (REPORTS_DIR / f"best_params_{policy}.json").write_text(json.dumps(best, indent=2))
        rows.append({"policy": policy, "description": label, "n_rows": len(X),
                     "rmse_mean": np.mean(fold_rmse), "rmse_std": np.std(fold_rmse), "folds": fold_rmse,
                     "target_std": float(y.std())})
    table = pd.DataFrame(rows)
    table.to_csv(REPORTS_DIR / "policy_rmse.csv", index=False)
    print(table.drop(columns="folds").to_string(index=False))
    return table


if __name__ == "__main__":
    run()
