# Chinese Thermal Comfort ML

[![tests](https://github.com/Akshay1995-alt/Chinese-Thermal-Comfort-Model-ML/actions/workflows/tests.yml/badge.svg)](https://github.com/Akshay1995-alt/Chinese-Thermal-Comfort-Model-ML/actions/workflows/tests.yml)

This project replicates the Chinese-dataset part of **Guo et al. (2026), "Toward smarter HVAC control: Machine learning reveals hidden drivers in thermal comfort databases"**, *Energy and AI* 24, 100709 ([doi:10.1016/j.egyai.2026.100709](https://doi.org/10.1016/j.egyai.2026.100709)). This is an independent learning replication, not the authors' code.

It is organised as a **day-by-day learning guide**: each step of the project (problem formulation, data cleaning, EDA, model training, result evaluation) is its own notebook. Start with [DAYWISE_PLAN.md](DAYWISE_PLAN.md).

## Main finding
How missing **mean radiant temperature (MRT)** is handled changes how important air temperature looks compared with MRT (the **Ta : MRT sensitivity ratio**). Keeping the rows with a hidden MRT (policy B) makes air temperature look more dominant than the measured-only analysis (policy C), the same direction as in the paper.

![Ta:MRT ratio by policy](reports/figures/ta_mrt_ratio_by_policy.png)

Prediction error depends strongly on how the model is tested. With random folds the RMSE is about 0.82, but when whole contributors are held out (a new building) it is about 0.98, close to the paper's 0.98 for policies B and C:

![RMSE: random folds vs unseen contributors](reports/figures/day09_rmse_random_vs_group.png)

## What the project does
1. **Predicts the thermal sensation vote (TSV)** of occupants from room, person and building data with LightGBM (regression, metric: RMSE), and compares it with the PMV formula.
2. **Predicts the data-quality class** (Class I / II / III) of a record with a Random Forest.
3. **Compares three ways of handling missing MRT** - impute, keep null, measured-only - and shows how the choice changes the Ta : MRT ratio.
4. **Evaluates the results** against the numbers reported in the paper.

## Key results (see [reports/RESULTS.md](reports/RESULTS.md))
| Policy | RMSE, random folds | RMSE, unseen contributors | Ta : MRT | Paper RMSE / Ta : MRT (Global) |
|---|---|---|---|---|
| A - impute | 0.820 | 0.988 | 1.81 | 0.839 / 2.53 |
| B - keep null MRT | 0.821 | 0.979 | 2.69 | 0.979 / 4.46 |
| C - measured only | 0.848 | 0.983 | 2.35 | 0.980 / 1.90 |

Always predicting the mean gives an RMSE of about 1.13. Quality classifier: macro-F1 about 0.99 on a random split but about 0.70 when a whole contributor is held out (paper: F1 0.72-0.90).

## Limitations
- **Only the Chinese data.** The ASHRAE steps of the paper (label transfer, QA-flag check, VAE test) are not reproduced; absolute values are not comparable with the paper's combined 151,011-row data.
- **"Missing MRT" is reconstructed.** The Chinese files never leave MRT empty, so rows where MRT equals air temperature without an independent globe reading (41 %) are treated as missing.
- **Random-fold results are optimistic** (same building in train and test). Use the held-out-contributor numbers for new buildings.
- **The paper's ordering of the policies is not reproduced:** here A is not between B and C.
- **The quality classifier scores are inflated** because its features describe how complete a record is, which is how the classes are defined.
- Sensitivity describes the **model**, not the physics of real rooms.

## Folder layout
```text
chinese-thermal-comfort-ml/
├─ data/
│  ├─ raw/          3 original CSV files (Class I, II, III) - not in the repository
│  ├─ interim/      combined file with readable column names (Day 01)
│  └─ processed/    cleaned table (Day 03)
├─ docs/
│  └─ 01_modeling_design_decisions.ipynb    why the project is built this way
├─ models/          saved LightGBM model (policy A)
├─ notebooks/       Day 01 - Day 09 (see below)
├─ reports/
│  ├─ figures/      all plots
│  └─ RESULTS.md    final results and comparison with the paper
├─ src/
│  └─ chinese_ml/   scripted pipeline (final numbers)
├─ tests/           unit tests for cleaning, policies and statistics
├─ DAYWISE_PLAN.md
└─ README.md
```

## Notebooks (run in order)
| Day | Notebook | Project part |
|---|---|---|
| 01 | `day_01_environment_setup` | Setup, first data load |
| 02 | `day_02_problem_formulation` | Problem formulation |
| 03 | `day_03_data_cleaning` | Data cleaning |
| 04 | `day_04_exploratory_data_analysis` | EDA |
| 05 | `day_05_quality_classifier` | Model: data-quality class |
| 06 | `day_06_base_model` | Model: thermal sensation (LightGBM) vs baselines incl. PMV |
| 07 | `day_07_missing_data_policies` | Model: policies A / B / C, random and held-out-contributor RMSE |
| 08 | `day_08_sensitivity_analysis` | Sensitivity analysis |
| 09 | `day_09_results_evaluation` | Result evaluation |

## Setup
```powershell
git clone https://github.com/Akshay1995-alt/Chinese-Thermal-Comfort-Model-ML.git
cd Chinese-Thermal-Comfort-Model-ML
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```
Then open the notebooks in VS Code / JupyterLab with the `.venv` kernel. Run the tests with `python -m pytest`.

### Data (not included in this repository)
Download the **Chinese Thermal Comfort Dataset** (Yang et al., *Scientific Data* 2023, [doi:10.1038/s41597-023-02568-3](https://doi.org/10.1038/s41597-023-02568-3), files on [OSF](https://osf.io/d465n/)) and place these three files in `data/raw/`:

- `Chinese Thermal Comfort Dataset Class I.csv`
- `Chinese Thermal Comfort Dataset Class II.csv`
- `Chinese Thermal Comfort Dataset Class III.csv`

Check the dataset's licence before redistributing it. The CSV files are git-ignored on purpose. Day 09 only needs the tables already committed in `reports/`, so it runs without the raw data.

## Notebooks vs scripted pipeline
The notebooks use short, simple code so each step is easy to follow. The package `src/chinese_ml` runs the slower, closer-to-the-paper version (Optuna tuning, 50 Monte Carlo repetitions with refitting) and writes tables into `reports/`. Day 09 reads those tables, so the two give slightly different numbers:

| Quantity | Notebook (simple) | Script (final) |
|---|---|---|
| Quality classifier macro-F1, random split | 0.99 (Day 05) | 0.997 |
| RMSE policy A / B / C, random folds | 0.822 / 0.821 / 0.849 (Day 07) | 0.820 / 0.821 / 0.848 |
| RMSE policy A / B / C, unseen contributors | 0.971 / 0.972 / 1.001 (Day 07) | 0.988 / 0.979 / 0.983 |
| Ta : MRT policy A / B / C | 2.16 / 2.86 / 2.09 (Day 08, 1 model, 20 repetitions) | 1.81 / 2.69 / 2.35 (50 refits) |

```powershell
python -m chinese_ml.quality            # quality-class classifier
python -m chinese_ml.train              # policies A/B/C, random-fold CV RMSE (Optuna, slow)
python -m chinese_ml.train --group      # RMSE with held-out contributors
python -m chinese_ml.train --save-model # fit and save models/lgbm_policyA.txt
python -m chinese_ml.sensitivity        # perturbation sensitivity, Ta:MRT ratio
python -m chinese_ml.interpret          # SHAP
```

| Module | Purpose |
|---|---|
| `config.py` | paths, column names, feature lists and groups |
| `data.py` | loading (GBK) and cleaning of the three class files |
| `preprocessing.py` | missing-data policies A / B / C |
| `quality.py` | data-quality classifier |
| `models.py`, `tune.py`, `train.py` | LightGBM, Optuna search, cross-validation, saved model |
| `sensitivity.py`, `evaluate.py`, `interpret.py` | perturbation analysis, statistics, SHAP |
