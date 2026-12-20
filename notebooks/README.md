# Notebooks (Day-by-Day Learning Sequence)

We follow [DAYWISE_PLAN.md](../DAYWISE_PLAN.md). Run the notebooks **in order**; each one reads the file saved by an earlier notebook.

| Notebook | Part of the project | Reads | Saves |
|---|---|---|---|
| `day_01_environment_setup.ipynb` | Setup: check libraries, load the 3 raw files, rename columns | `data/raw/*.csv` | `data/interim/day01_all_classes_renamed.csv` |
| `day_02_problem_formulation.ipynb` | Problem formulation: target, features, the 3 missing-data policies | interim file | - |
| `day_03_data_cleaning.ipynb` | Data cleaning: typos, age ranges, range checks, MRT flag | interim file | `data/processed/day03_clean.csv` |
| `day_04_exploratory_data_analysis.ipynb` | EDA: target, missing values, Ta vs MRT, context | clean file | figures in `reports/figures/` |
| `day_05_quality_classifier.ipynb` | Model 1: predict data-quality class I / II / III | clean file | figures |
| `day_06_base_model.ipynb` | Model 2: LightGBM for thermal sensation vs baselines (mean, raw and calibrated PMV, linear regression) | clean file | figures |
| `day_07_missing_data_policies.ipynb` | Model 3: policies A / B / C, RMSE on random folds and on held-out contributors | clean file | figures |
| `day_08_sensitivity_analysis.ipynb` | Sensitivity analysis and Ta:MRT ratio | clean file | figures |
| `day_09_results_evaluation.ipynb` | Result evaluation: comparison with the paper | `reports/*.csv` | figures |

The design decisions and the differences from the paper are written down in [docs/01_modeling_design_decisions.ipynb](../docs/01_modeling_design_decisions.ipynb).

## Notebooks vs scripts
The notebooks use short, simple code so each step is easy to follow. The package `src/chinese_ml/` contains the slower scripted pipeline (Optuna tuning, 50 Monte Carlo repetitions with refitting). Day 09 reads the tables that this pipeline writes to `reports/`:

```powershell
python -m chinese_ml.quality
python -m chinese_ml.train
python -m chinese_ml.sensitivity
python -m chinese_ml.interpret
```

Use the Python interpreter from your project `.venv` as the notebook kernel (see the setup steps in the main README).
