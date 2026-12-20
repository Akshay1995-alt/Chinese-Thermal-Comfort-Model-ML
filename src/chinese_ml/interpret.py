"""SHAP interpretation of the thermal-sensation regressor (paper Section 3.3)."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from .config import FIGURES_DIR, REPORTS_DIR, SEED
from .data import load_clean
from .models import make_regressor
from .preprocessing import prepare


def run(policy: str = "A", sample_size: int = 3000) -> pd.Series:
    df = load_clean()
    X, y, _ = prepare(df, policy)
    params = json.loads((REPORTS_DIR / f"best_params_{policy}.json").read_text())
    model = make_regressor(params).fit(X, y)
    sample = X.sample(min(sample_size, len(X)), random_state=SEED)
    values = shap.TreeExplainer(model).shap_values(sample)
    importance = pd.Series(np.abs(values).mean(axis=0), index=X.columns).sort_values(ascending=False)
    importance.to_csv(REPORTS_DIR / f"shap_importance_policy{policy}.csv", header=["mean_abs_shap"])
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    importance.head(15).iloc[::-1].plot.barh(figsize=(7, 5))
    plt.xlabel("mean(|SHAP|) on TSV")
    plt.title(f"SHAP importance - policy {policy}")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / f"shap_importance_policy{policy}.png", dpi=150)
    plt.close()
    print(importance.head(15).round(4).to_string())
    return importance


if __name__ == "__main__":
    run()
