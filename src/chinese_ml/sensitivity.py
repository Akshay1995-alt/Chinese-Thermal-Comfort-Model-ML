"""Quality-aware perturbation sensitivity (paper Sections 3.3, 4.2-4.6) on the Chinese dataset.

Per policy (A/B/C): simple +-10% perturbation (SP) and 50 Monte Carlo (MC) iterations in which the model
is refitted with a new seed and numeric inputs are scaled by U(0.9, 1.1) (categoricals: 10% of rows are
re-labelled). Sensitivity = mean |prediction shift| in TSV units; Ta:MRT is the ratio of iteration means
with a percentile-bootstrap CI (B = 2000).
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import (CATEGORICAL_FEATURES, FEATURE_GROUPS, FIGURES_DIR, NUMERIC_FEATURES, REPORTS_DIR, SEED)
from .data import load_clean
from .evaluate import bootstrap_ratio, rank_agreement
from .models import make_regressor
from .preprocessing import POLICIES, prepare

RELABEL_FRACTION = 0.10


def _relabel(column: pd.Series, rng: np.random.Generator, fraction: float = RELABEL_FRACTION) -> pd.Series:
    """Swap a random share of rows to a different valid category (NaN rows are left untouched)."""
    categories = column.cat.categories
    k = len(categories)
    codes = column.cat.codes.to_numpy().copy()
    pick = (rng.random(len(codes)) < fraction) & (codes >= 0)
    codes[pick] = (codes[pick] + 1 + rng.integers(0, k - 1, size=pick.sum())) % k
    return pd.Series(pd.Categorical.from_codes(codes, categories), index=column.index)


def _perturb(X: pd.DataFrame, columns, rng: np.random.Generator, mode: str, factor: float = 1.0) -> pd.DataFrame:
    """Return a copy of X with `columns` perturbed ('mc' = U(0.9,1.1) per row, 'fixed' = x * factor)."""
    Xp = X.copy()
    for col in columns:
        if col in NUMERIC_FEATURES:
            scale = rng.uniform(0.9, 1.1, len(X)) if mode == "mc" else factor
            Xp[col] = X[col].to_numpy() * scale
        else:
            Xp[col] = _relabel(X[col], rng)
    return Xp


def _shift(model, X: pd.DataFrame, base: np.ndarray, columns, rng, mode, factor=1.0) -> float:
    return float(np.mean(np.abs(model.predict(_perturb(X, columns, rng, mode, factor)) - base)))


def simple_perturbation(model, X: pd.DataFrame) -> pd.Series:
    """One-shot +-10% (numerics) / 10% re-label (categoricals); absolute mean shift, +/-10% averaged."""
    base = model.predict(X)
    rng = np.random.default_rng(SEED)
    out = {}
    for col in NUMERIC_FEATURES:
        out[col] = 0.5 * (_shift(model, X, base, [col], rng, "fixed", 1.1)
                          + _shift(model, X, base, [col], rng, "fixed", 0.9))
    for col in CATEGORICAL_FEATURES:
        out[col] = _shift(model, X, base, [col], rng, "mc")
    return pd.Series(out)


def monte_carlo(X: pd.DataFrame, y: pd.Series, params: dict, n_iter: int = 50):
    """Refit per iteration, perturb every feature and group; returns three iteration-by-feature frames."""
    single, grouped = [], []
    for i in range(n_iter):
        rng = np.random.default_rng(SEED + 1000 + i)
        model = make_regressor(params, seed=SEED + i).fit(X, y)
        base = model.predict(X)
        single.append({c: _shift(model, X, base, [c], rng, "mc") for c in NUMERIC_FEATURES + CATEGORICAL_FEATURES})
        grouped.append({g: _shift(model, X, base, cols, rng, "mc") for g, cols in FEATURE_GROUPS.items()})
        if (i + 1) % 10 == 0:
            print(f"  MC iteration {i + 1}/{n_iter}", flush=True)
    single, grouped = pd.DataFrame(single), pd.DataFrame(grouped)
    return single[NUMERIC_FEATURES], single[CATEGORICAL_FEATURES], grouped


def run_policy(df: pd.DataFrame, policy: str, n_iter: int = 50) -> dict:
    X, y, _ = prepare(df, policy)
    params = json.loads((REPORTS_DIR / f"best_params_{policy}.json").read_text())
    print(f"policy {policy}: {len(X)} rows", flush=True)

    sp = simple_perturbation(make_regressor(params).fit(X, y), X)
    mc_num, mc_cat, mc_grp = monte_carlo(X, y, params, n_iter)
    for name, frame in (("numeric", mc_num), ("categorical", mc_cat), ("group", mc_grp)):
        frame.to_csv(REPORTS_DIR / f"mc_{name}_policy{policy}.csv", index_label="iteration")
    sp.to_csv(REPORTS_DIR / f"sp_policy{policy}.csv", header=["sp_shift"], index_label="feature")

    ratio, lo, hi = bootstrap_ratio(mc_num["ta"], mc_num["mean_radiant_temperature"])
    mc_mean = pd.concat([mc_num.mean(), mc_cat.mean()])
    agreement = {
        "numeric": rank_agreement(sp[NUMERIC_FEATURES], mc_mean[NUMERIC_FEATURES]),
        "categorical": rank_agreement(sp[CATEGORICAL_FEATURES], mc_mean[CATEGORICAL_FEATURES], ks=(3, 5)),
    }
    return {"policy": policy, "n_rows": len(X), "ta_mrt": ratio, "ta_mrt_lo": lo, "ta_mrt_hi": hi,
            "mc_numeric": mc_num, "mc_categorical": mc_cat, "mc_group": mc_grp, "sp": sp, "agreement": agreement}


def plot_results(results: dict) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    policies = list(results)
    colors = {"A": "#f4a300", "B": "#d62728", "C": "#2ca02c"}

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ratios = [results[p]["ta_mrt"] for p in policies]
    errs = [[results[p]["ta_mrt"] - results[p]["ta_mrt_lo"] for p in policies],
            [results[p]["ta_mrt_hi"] - results[p]["ta_mrt"] for p in policies]]
    ax.bar([f"({p}) {POLICIES[p]}" for p in policies], ratios, yerr=errs, color=[colors[p] for p in policies])
    ax.set_ylabel("Ta : MRT sensitivity ratio")
    ax.set_title("MRT missingness policy vs Ta:MRT leverage (China dataset)")
    plt.xticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "ta_mrt_ratio_by_policy.png", dpi=150)
    plt.close()

    for kind, key in (("numeric", "mc_numeric"), ("categorical", "mc_categorical")):
        fig, ax = plt.subplots(figsize=(11, 4.5))
        order = results["A"][key].mean().sort_values(ascending=False).index
        width = 0.8 / len(policies)
        for j, p in enumerate(policies):
            means = results[p][key].mean()[order]
            sem = results[p][key].std()[order] * 1.96 / np.sqrt(len(results[p][key]))
            ax.bar(np.arange(len(order)) + j * width, means, width, yerr=sem, label=f"({p}) {POLICIES[p]}", color=colors[p])
        ax.set_xticks(np.arange(len(order)) + width * (len(policies) - 1) / 2)
        ax.set_xticklabels(order, rotation=40, ha="right")
        ax.set_ylabel("Mean |dTSV| (Monte Carlo)")
        ax.set_title(f"Monte Carlo perturbation sensitivity - {kind} features")
        ax.legend()
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / f"mc_sensitivity_{kind}.png", dpi=150)
        plt.close()

    fig, ax = plt.subplots(figsize=(9, 4))
    groups = list(FEATURE_GROUPS)
    for j, p in enumerate(policies):
        ax.bar(np.arange(len(groups)) + j * 0.27, results[p]["mc_group"].mean()[groups], 0.27,
               label=f"({p}) {POLICIES[p]}", color=colors[p])
    ax.set_xticks(np.arange(len(groups)) + 0.27)
    ax.set_xticklabels(groups)
    ax.set_ylabel("Mean |dTSV|")
    ax.set_title("Joint (grouped) perturbation sensitivity")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "mc_sensitivity_groups.png", dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.imshow(results["A"]["mc_numeric"].to_numpy().T, aspect="auto", cmap="viridis")
    ax.set_yticks(range(len(NUMERIC_FEATURES)))
    ax.set_yticklabels(NUMERIC_FEATURES, fontsize=8)
    ax.set_xlabel("Monte Carlo iteration")
    ax.set_title("Per-iteration mean |dTSV|, numeric features (policy A)")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "mc_heatmap_numeric_policyA.png", dpi=150)
    plt.close()


def run(n_iter: int = 50) -> pd.DataFrame:
    df = load_clean()
    results = {p: run_policy(df, p, n_iter) for p in POLICIES}
    plot_results(results)
    rmse = pd.read_csv(REPORTS_DIR / "policy_rmse.csv").set_index("policy") if (REPORTS_DIR / "policy_rmse.csv").exists() else None
    rows = []
    for p, r in results.items():
        row = {"policy": p, "description": POLICIES[p], "n_rows": r["n_rows"], "ta_mrt": r["ta_mrt"],
               "ci_lo": r["ta_mrt_lo"], "ci_hi": r["ta_mrt_hi"]}
        if rmse is not None:
            row.update(rmse_mean=rmse.loc[p, "rmse_mean"], rmse_std=rmse.loc[p, "rmse_std"])
        for kind, agree in r["agreement"].items():
            row.update({f"{kind}_{k}": v for k, v in agree.items()})
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(REPORTS_DIR / "policy_summary.csv", index=False)
    top = pd.DataFrame({f"MC_{p}": pd.concat([r["mc_numeric"].mean(), r["mc_categorical"].mean(), r["mc_group"].mean()])
                        for p, r in results.items()})
    top.to_csv(REPORTS_DIR / "sensitivity_means_by_policy.csv", index_label="feature_or_group")
    print(summary.to_string(index=False))
    return summary


if __name__ == "__main__":
    run()
