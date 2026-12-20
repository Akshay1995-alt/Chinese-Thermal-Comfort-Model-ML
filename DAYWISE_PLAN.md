# Chinese Thermal Comfort ML - Day-by-Day Plan

A beginner-friendly roadmap that replicates the Chinese-dataset part of *Guo et al. (2026), "Toward smarter HVAC control: Machine learning reveals hidden drivers in thermal comfort databases"* (doi:10.1016/j.egyai.2026.100709).

Each day is one notebook in `notebooks/`. Run them in order.

---

## Phase 1: Setup, Problem & Data (Days 1-3)

### Day 1: Environment Setup & First Data Load
- **Notebook:** `notebooks/day_01_environment_setup.ipynb`
- **ML Concept:** Reproducible environment, reading files with a special encoding (GBK).
- **Tasks:** check library versions, load the three class files, rename the 43 columns, save one UTF-8 file.
- **Deliverable:** `data/interim/day01_all_classes_renamed.csv`

### Day 2: Problem Formulation
- **Notebook:** `notebooks/day_02_problem_formulation.ipynb`
- **ML Concept:** Target vs features, regression, data leakage, evaluation metric (RMSE).
- **Tasks:** define the target (thermal sensation vote), the inputs, the features that must *not* be used, and the three missing-data policies A / B / C.
- **Deliverable:** A clear problem statement.

### Day 3: Data Cleaning
- **Notebook:** `notebooks/day_03_data_cleaning.ipynb`
- **ML Concept:** Data quality, typos, mixed formats, plausible ranges, duplicates.
- **Tasks:** tidy text, fix typos, convert age ranges, check ranges and duplicates, flag rows where MRT is a copy of air temperature.
- **Deliverable:** `data/processed/day03_clean.csv`

---

## Phase 2: Exploratory Data Analysis (Day 4)

### Day 4: EDA
- **Notebook:** `notebooks/day_04_exploratory_data_analysis.ipynb`
- **ML Concept:** Class balance, missingness patterns, correlation.
- **Tasks:** target distribution, missing values per quality class, Ta vs MRT, TSV vs temperature, context (season, climate zone), correlation matrix.
- **Deliverable:** Figures in `reports/figures/` and a list of modelling consequences.

---

## Phase 3: Model Training (Days 5-7)

### Day 5: Data-Quality Classifier
- **Notebook:** `notebooks/day_05_quality_classifier.ipynb`
- **ML Concept:** Classification, Random Forest, cross-validation, precision / recall / F1, leave-one-group-out testing.
- **Deliverable:** Classifier predicting Class I / II / III.

### Day 6: Base Model for Thermal Sensation
- **Notebook:** `notebooks/day_06_base_model.ipynb`
- **ML Concept:** Train / test split, baselines (mean, PMV raw and calibrated, linear regression), LightGBM, RMSE / MAE / R2, feature importance.
- **Deliverable:** LightGBM model that beats the baselines.

### Day 7: Missing-Data Policies A / B / C
- **Notebook:** `notebooks/day_07_missing_data_policies.ipynb`
- **ML Concept:** Imputation vs native missing-value handling vs complete cases, 5-fold cross-validation, and a group split (hold out whole contributors) to avoid optimistic results.
- **Deliverable:** RMSE table for the three policies on random folds and on unseen contributors.

---

## Phase 4: Interpretation & Results (Days 8-9)

### Day 8: Sensitivity Analysis
- **Notebook:** `notebooks/day_08_sensitivity_analysis.ipynb`
- **ML Concept:** Perturbation (+-10 %), Monte Carlo, bootstrap confidence interval, rank agreement, grouped features.
- **Deliverable:** Sensitivity ranking and Ta:MRT ratio for each policy.

### Day 9: Result Evaluation
- **Notebook:** `notebooks/day_09_results_evaluation.ipynb`
- **Tasks:** compare the scripted-pipeline results (`reports/`) with the paper, list what was and was not reproduced, limitations, next steps.
- **Deliverable:** Final scorecard (see also `reports/RESULTS.md`).

---

## Supporting material
- `docs/01_modeling_design_decisions.ipynb` - why the project is designed this way and how it differs from the paper.
- `src/chinese_ml/` - the scripted pipeline used for the final numbers.
