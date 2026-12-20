# Replication of Guo et al. (2026), *Energy and AI* 24, 100709 — Chinese dataset only

Paper: doi:10.1016/j.egyai.2026.100709. Data: the three class files in `data/raw/` (41,977 rows; Class I 7,246 / II 26,184 / III 8,547).
Reproduce with (from the project root, venv active, `pip install -e .`):

```powershell
python -m chinese_ml.quality      # data-quality classifier (paper 4.1.1)
python -m chinese_ml.train        # policies A/B/C, 5-fold CV + Optuna (paper 4.2)
python -m chinese_ml.train --group      # same policies, whole contributors held out
python -m chinese_ml.train --save-model # saves models/lgbm_policyA.txt
python -m chinese_ml.sensitivity  # SP + 50x Monte Carlo sensitivity, Ta:MRT ratio (paper 4.3-4.5)
python -m chinese_ml.interpret    # SHAP on the TSV regressor
```

## What could / could not be reproduced
| Paper component | Status |
|---|---|
| Quality classifier (RF, 10-fold CV, Table 3) | Done, with adapted features (see below) |
| LightGBM TSV regression, policies A/B/C, shared 5-fold CV + inner Optuna, RMSE (Table 6) | Done on China data |
| SP ±10% and MC (50 iterations) sensitivity, Ta:MRT ratio with 2000-sample bootstrap CI, SP-vs-MC rank agreement, grouped sets | Done on China data |
| ASHRAE label transfer, ASHRAE QA-flag comparison (Table 4), VAE test, Global/ASHRAE columns | **Not possible** — ASHRAE data is not in `data/raw/` |
| PyCaret AutoML | Replaced by a manual comparison (RF / ExtraTrees / LightGBM / LogReg) and direct LightGBM + Optuna |
| `latitude`/`longitude` features | Omitted (no geocoding offline); `city` is used as the location proxy in `locset` |
| Multi-height features (`ta_range`, `vel_range`, `tg_range`) | Not buildable: every row is measured at 1.1 m. Replaced by completeness, Ta/Tg/MRT disagreement, reporting-resolution features |
| MRT missingness | MRT is never null in the China files; where it has no independent globe reading (Tg missing or equal to Ta) it equals Ta. Those 17,116 rows (41%) are treated as "MRT missing" (`mrt_fallback`): **A** keeps MRT = Ta (+ JOS3 demographic defaults), **B** sets it to NaN, **C** drops the rows |

## 1. Quality classifier (paper Table 3: F1 0.90 / 0.80 / 0.72)
Stratified 70/30 split, models compared by 10-fold CV macro-F1 on the training part (LightGBM 0.9964, RF 0.9962, ExtraTrees 0.9962, LogReg 0.970; RF used, as in the paper).

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| I | 1.000 | 0.999 | 0.999 | 2,174 |
| II | 0.997 | 0.999 | 0.998 | 7,856 |
| III | 0.996 | 0.991 | 0.994 | 2,564 |

Hold-out accuracy 0.997, macro-F1 0.997. This is far above the paper because the grade is defined by how much information a record carries, and the engineered completeness features encode that directly; a random row split also lets site habits leak. Holding out whole contributors (7-fold) gives macro-F1 0.70 on average (0.36–0.99, `quality_contributor_holdout_cv.csv`), the more honest generalisation figure. Top SHAP drivers: environmental/surface completeness (Class I), `var`, `vel_decimals`, completeness (II/III).

## 2. Missingness policies (paper Table 6)
| Policy | Rows | RMSE, random 5-fold | RMSE, held-out contributor (7-fold) | Ta:MRT [95% CI] | Paper (Global) RMSE / Ta:MRT |
|---|---|---|---|---|---|
| A impute MRT→Ta | 41,977 | 0.820 ± 0.009 | 0.988 ± 0.123 | 1.812 [1.793, 1.831] | 0.839 / 2.533 (China-only A: 3.146) |
| B keep null MRT | 41,977 | 0.821 ± 0.010 | 0.979 ± 0.119 | 2.691 [2.657, 2.726] | 0.979 / 4.462 |
| C measured-only | 24,861 | 0.848 ± 0.011 | 0.983 ± 0.189 | 2.348 [2.329, 2.368] | 0.980 / 1.895 |

Findings: B > C holds (keeping null-MRT rows inflates Ta leverage, ×1.15 here vs ×2.36 in the paper). The paper's A-between-B-and-C ordering and the A-RMSE advantage are **not** reproduced: RMSE is essentially equal for A and B, and A has the lowest ratio. Likely reasons: with a ~41% MRT-fallback share but only China data, MRT/Ta/To are already near-collinear in the source files, and policy A also fills missing height/weight/age/gender with defaults while B/C keep NaNs (so A vs B/C differs in more than MRT, as in the paper's design). Absolute values are not comparable to the paper's Global model.

**Random vs held-out folds.** Random folds put rows of the same building in train and test and are optimistic. With whole contributors held out (`python -m chinese_ml.train --group`, tuned parameters reused) the RMSE of all three policies rises to about 0.98, essentially the paper's value for B and C, and the differences between policies (≤ 0.01) are far smaller than the spread between contributors (std ≈ 0.12–0.19). Accuracy alone therefore cannot separate the policies.

## 2b. LightGBM vs PMV (notebook Day 06, one 80/20 split)
| Predictor | RMSE |
|---|---|
| Always the mean | 1.111 |
| PMV (`pmv_ce`, raw, clipped to ±3) | 1.247 |
| PMV, linearly calibrated on the training rows (TSV = 0.19 + 0.44·PMV) | 1.000 |
| Linear regression on the numeric inputs | 0.978 |
| LightGBM (policy A) | 0.815 |

Raw PMV looks worse than the mean mainly because of a scale mismatch (PMV spans about −9…+7, votes ±3); calibrated PMV (r = 0.44 with TSV) is a reasonable baseline that LightGBM beats clearly. This is a random-split comparison, so the same optimism caveat applies.

## 3. Sensitivity (mean |ΔTSV|, policy A; paper's China findings in brackets)
- Numerics: `height_cm` 0.119, `to` 0.113, `ta` 0.110, `weight_kg` 0.072, MRT 0.061, age 0.049, clo 0.048, rh 0.047, met 0.028, vel 0.010 — anthropometrics, Ta and To lead, velocity is last [China: height_cm, Ta, To, weight_kg lead; anthropometrics strong ✔].
- Categoricals: `city` 0.032 > `season` 0.020 > `coolingsys` 0.017 > gender 0.008 > quality class 0.007 > building_type 0.006 > contributor 0.004 > climate_zone 0.002 [city leads, season/building_type second tier, gender/class negligible ✔].
- Groups: `perset` 0.194 ≥ `pmvset` 0.184 > `perMVt` 0.169 > `radset` 0.140 > `taset` 0.110 > `locset` 0.032 > `SYSset` 0.022 ≈ `wetset` 0.022 > `airset` 0.010. Personal/demographic inputs rival the PMV set [paper: anthropometric prominence in China ✔].
- SP vs MC agreement (numerics): Kendall τb 0.82, Spearman 0.93, Jaccard@5 1.0 (policy A) [paper: τb ≈ 0.82, ρ ≈ 0.93 ✔]; categoricals τb = 1.0 ✔ (policy B: categorical τb 0.93; numeric τb 0.82, Jaccard@5 0.67).
- SHAP on the regressor (policy A): `to`, `ta`, `city`, `season`, `coolingsys`, `vel`, `rh`, `clo`, MRT lead.

Caveats: random-fold CV (same site in train and test) flatters RMSE, see the held-out-contributor column in section 2; MC uses a per-row U(0.9, 1.1) multiplier and a 10% relabel for categoricals; the TSV target is largely integer-valued; the sensitivity analysis has not been repeated under contributor-holdout.
Figures are in `reports/figures/`, raw tables in `reports/`. Step-by-step versions of each part are in `notebooks/` (Day 05 quality classifier, Day 06 base model and PMV, Day 07 policies, Day 08 sensitivity, Day 09 evaluation).
