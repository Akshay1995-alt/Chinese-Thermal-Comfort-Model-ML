"""Metrics and statistics used by the policy comparison and sensitivity analysis."""

import numpy as np
from scipy.stats import kendalltau, spearmanr


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true) - np.asarray(y_pred)) ** 2)))


def bootstrap_ratio(num: np.ndarray, den: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Ratio of means (paper Eq. 1) with a percentile-bootstrap CI over the paired per-iteration series."""
    num, den = np.asarray(num, float), np.asarray(den, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(num), size=(n_boot, len(num)))
    ratios = num[idx].mean(axis=1) / den[idx].mean(axis=1)
    lo, hi = np.percentile(ratios, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(num.mean() / den.mean()), float(lo), float(hi)


def rank_agreement(a, b, ks=(3, 5)) -> dict:
    """Kendall tau-b, Spearman rho and Jaccard@k between two sensitivity vectors indexed by feature."""
    common = a.index.intersection(b.index)
    a, b = a[common], b[common]
    result = {"kendall_tau_b": float(kendalltau(a, b, variant="b").statistic),
              "spearman_rho": float(spearmanr(a, b).statistic)}
    for k in ks:
        top_a, top_b = set(a.nlargest(k).index), set(b.nlargest(k).index)
        result[f"jaccard@{k}"] = len(top_a & top_b) / len(top_a | top_b)
    return result
