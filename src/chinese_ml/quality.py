"""Data-quality labelling (paper Section 3.1.1 / 4.1.1): predict Class I/II/III from completeness and variability features.

The ASHRAE part of the paper (label transfer, QA-flag comparison, VAE test) needs the ASHRAE database
and is not reproduced here; only the classifier trained on the Chinese dataset is.
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import FIGURES_DIR, PROCESSED_DIR, QUALITY_LABELS, REPORTS_DIR, SEED
from .data import load_clean

ENV_COLS = ["ta", "rh", "vel", "tg", "t_roof", "t_wall", "t_floor", "to", "mean_radiant_temperature",
            "radiant_asymmetry"]
OUTDOOR_COLS = ["ta_out_rt", "ta_out_daily", "ta_out", "ta_out_7d", "ta_out_15d", "rh_out", "vel_out"]
PHYS_COLS = ["clothing_insulation", "metabolic_rate", "thermal_sensation", "thermal_comfort",
             "thermal_acceptability"]
DEMO_COLS = ["gender", "age", "height_cm", "weight_kg", "living_years"]
BUILDING_COLS = ["floors", "room_size", "room_height", "building_function"]
CORE_NUMERIC = ["ta", "tg", "mean_radiant_temperature", "to"]


def _decimals(series: pd.Series, max_places: int = 3) -> pd.Series:
    """Reporting resolution: number of decimal places needed to represent each value."""
    values = series.to_numpy(dtype=float)
    places = np.full(len(values), np.nan)
    for d in range(max_places, -1, -1):
        scaled = values * 10**d
        exact = np.abs(scaled - np.round(scaled)) < 1e-6
        places = np.where(exact, d, places)
    return pd.Series(places, index=series.index)


def engineer_quality_features(df: pd.DataFrame) -> pd.DataFrame:
    """Completeness (non-null share) and variability proxies, analogous to paper Table S1 / A.7.

    The raw Chinese files hold one measurement height per row (always 1.1 m), so the paper's multi-height
    range features (ta_range, vel_range, tg_range) cannot be built; completeness of the surface, outdoor
    and radiant fields plus Ta/Tg/MRT disagreement stand in for them.
    """
    groups = {"env": ENV_COLS, "outdoor": OUTDOOR_COLS, "phys": PHYS_COLS, "demo": DEMO_COLS,
              "building": BUILDING_COLS, "surface": ["t_roof", "t_wall", "t_floor"]}
    feats = pd.DataFrame(index=df.index)
    for name, cols in groups.items():
        filled = df[cols].notna()
        feats[f"{name}_filled"] = filled.sum(axis=1)
        feats[f"{name}_completeness"] = filled.mean(axis=1)
    feats["total_completeness"] = df[sum(groups.values(), [])].notna().mean(axis=1)
    feats["var"] = df[CORE_NUMERIC].var(axis=1)
    feats["sq_diff_ta_mrt"] = (df["ta"] - df["mean_radiant_temperature"]) ** 2
    feats["abs_diff_ta_tg"] = (df["ta"] - df["tg"]).abs()
    feats["abs_diff_ta_to"] = (df["ta"] - df["to"]).abs()
    feats["mrt_fallback"] = df["mrt_fallback"]
    for col in ["ta", "vel", "clothing_insulation", "metabolic_rate"]:
        feats[f"{col}_decimals"] = _decimals(df[col])
    feats["tsv_is_integer"] = ((df["thermal_sensation"] % 1).abs() < 1e-6).astype(int)
    feats["has_pmv"] = df["pmv_ce"].notna().astype(int)
    return feats


def candidate_models() -> dict:
    return {
        "RandomForest": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED),
        "ExtraTrees": ExtraTreesClassifier(n_estimators=300, n_jobs=-1, random_state=SEED),
        "LightGBM": LGBMClassifier(n_estimators=300, learning_rate=0.05, random_state=SEED, verbose=-1),
        "LogisticRegression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)),
    }


def run(save_figures: bool = True) -> dict:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df = load_clean()
    X = engineer_quality_features(df).fillna(0)
    y = df["quality_class"].to_numpy()
    X_train, X_test, y_train, y_test, g_train, g_test = train_test_split(
        X, y, df["contributor"].to_numpy(), test_size=0.3, stratify=y, random_state=SEED)

    cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
    comparison = []
    for name, model in candidate_models().items():
        scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="f1_macro", n_jobs=-1)
        comparison.append({"model": name, "cv10_macro_f1_mean": scores.mean(), "cv10_macro_f1_std": scores.std()})
    comparison = pd.DataFrame(comparison).sort_values("cv10_macro_f1_mean", ascending=False)
    comparison.to_csv(REPORTS_DIR / "quality_model_comparison.csv", index=False)
    print(comparison.to_string(index=False))

    rf = RandomForestClassifier(n_estimators=500, n_jobs=-1, random_state=SEED).fit(X_train, y_train)
    pred = rf.predict(X_test)
    report = pd.DataFrame(classification_report(
        y_test, pred, target_names=list(QUALITY_LABELS.values()), output_dict=True, digits=3)).T
    report.loc[list(QUALITY_LABELS.values()), "TP"] = [int(((pred == k) & (y_test == k)).sum()) for k in QUALITY_LABELS]
    report.to_csv(REPORTS_DIR / "quality_classification_report.csv")
    print(report.round(3).to_string())

    # Stricter check: hold out whole contributors so the classifier cannot lean on site-specific habits.
    gkf = GroupKFold(n_splits=min(7, df["contributor"].nunique()))
    contributor_cv = []
    groups = df["contributor"].to_numpy()
    for train_idx, test_idx in gkf.split(X, y, groups):
        model = RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=SEED).fit(X.iloc[train_idx], y[train_idx])
        p = model.predict(X.iloc[test_idx])
        contributor_cv.append({"held_out_contributor": groups[test_idx][0], "n": len(test_idx),
                               "accuracy": float((p == y[test_idx]).mean()),
                               "macro_f1": f1_score(y[test_idx], p, average="macro")})
    contributor_cv = pd.DataFrame(contributor_cv)
    contributor_cv.to_csv(REPORTS_DIR / "quality_contributor_holdout_cv.csv", index=False)
    print(contributor_cv.round(3).to_string(index=False))

    cm = confusion_matrix(y_test, pred)
    pd.DataFrame(cm, index=QUALITY_LABELS.values(), columns=QUALITY_LABELS.values()).to_csv(
        REPORTS_DIR / "quality_confusion_matrix.csv")

    importance = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
    importance.to_csv(REPORTS_DIR / "quality_feature_importance.csv", header=["importance"])

    # SHAP per class (paper Fig. 4)
    sample = X_test.sample(min(1500, len(X_test)), random_state=SEED)
    sv = np.asarray(shap.TreeExplainer(rf).shap_values(sample))
    if sv.ndim == 3 and sv.shape[0] == len(sample):
        sv = np.moveaxis(sv, -1, 0)
    mean_abs = pd.DataFrame({QUALITY_LABELS[k]: np.abs(sv[k]).mean(axis=0) for k in QUALITY_LABELS}, index=X.columns)
    mean_abs.to_csv(REPORTS_DIR / "quality_shap_mean_abs.csv")

    if save_figures:
        ConfusionMatrixDisplay(cm, display_labels=list(QUALITY_LABELS.values())).plot(cmap="Blues", values_format="d")
        plt.title("Quality classifier - hold-out confusion matrix")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "quality_confusion_matrix.png", dpi=150)
        plt.close()
        fig, axes = plt.subplots(3, 1, figsize=(7, 10))
        for ax, (label, col) in zip(axes, mean_abs.items()):
            col.sort_values().tail(8).plot.barh(ax=ax, color=["#440154", "#21908d", "#fde725"][list(mean_abs).index(label)])
            ax.set_title(f"{label}: mean(|SHAP|)")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "quality_shap_top_features.png", dpi=150)
        plt.close()

    summary = {
        "n_rows": int(len(df)),
        "best_cv_model": comparison.iloc[0]["model"],
        "holdout_accuracy": float((pred == y_test).mean()),
        "holdout_macro_f1": float(f1_score(y_test, pred, average="macro")),
        "contributor_holdout_mean_macro_f1": float(contributor_cv["macro_f1"].mean()),
    }
    (REPORTS_DIR / "quality_summary.json").write_text(json.dumps(summary, indent=2))
    X.assign(quality_class=y).to_csv(PROCESSED_DIR / "quality_features.csv", index=False)
    print(summary)
    return summary


if __name__ == "__main__":
    run()
