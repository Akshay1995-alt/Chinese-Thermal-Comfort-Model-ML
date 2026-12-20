# Chinese Thermal Comfort ML

This project replicates the Chinese-dataset part of **Guo et al. (2026), "Toward smarter HVAC control: Machine learning reveals hidden drivers in thermal comfort databases"**, *Energy and AI* 24, 100709 ([doi:10.1016/j.egyai.2026.100709](https://doi.org/10.1016/j.egyai.2026.100709)). This is an independent learning replication, not the authors' code.

It is organised as a **day-by-day learning guide**: each step of the project (problem formulation, data cleaning, EDA, model training, result evaluation) is its own notebook. Start with [DAYWISE_PLAN.md](DAYWISE_PLAN.md).

## What the project does
1. **Predicts the thermal sensation vote (TSV)** of occupants from room, person and building data with LightGBM (regression, metric: RMSE).
2. **Predicts the data-quality class** (Class I / II / III) of a record with a Random Forest.
3. **Compares three ways of handling missing mean radiant temperature (MRT)** - impute, keep null, measured-only - and shows how the choice changes the **Ta : MRT sensitivity ratio**.
4. **Evaluates the results** against the numbers reported in the paper.

## Folder layout
```text
chinese-thermal-comfort-ml/
├─ data/
│  ├─ raw/          3 original CSV files (Class I, II, III)
│  ├─ interim/      combined file with readable column names (Day 01)
│  └─ processed/    cleaned table (Day 03)
├─ docs/
│  └─ 01_modeling_design_decisions.ipynb    why the project is built this way
├─ models/
├─ notebooks/       Day 01 - Day 09 (see below)
├─ reports/
│  ├─ figures/      all plots
│  └─ RESULTS.md    final results and comparison with the paper
├─ src/
│  └─ chinese_ml/   scripted pipeline (final numbers)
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
| 06 | `day_06_base_model` | Model: thermal sensation (LightGBM) |
| 07 | `day_07_missing_data_policies` | Model: policies A / B / C |
| 08 | `day_08_sensitivity_analysis` | Sensitivity analysis |
| 09 | `day_09_results_evaluation` | Result evaluation |

## Setup
```powershell
git clone <this-repository-url>
cd chinese-thermal-comfort-ml
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -e .
```
Then open the notebooks in VS Code / JupyterLab with the `.venv` kernel.

### Data (not included in this repository)
Download the **Chinese Thermal Comfort Dataset** (Yang et al., *Scientific Data* 2023, [doi:10.1038/s41597-023-02568-3](https://doi.org/10.1038/s41597-023-02568-3), files on [OSF](https://osf.io/d465n/)) and place these three files in `data/raw/`:

- `Chinese Thermal Comfort Dataset Class I.csv`
- `Chinese Thermal Comfort Dataset Class II.csv`
- `Chinese Thermal Comfort Dataset Class III.csv`

Check the dataset's licence before redistributing it. The CSV files are git-ignored on purpose.

## Scripted pipeline (used for the final numbers)
The notebooks use short, simple code. The package `src/chinese_ml` runs the slower, closer-to-the-paper version (Optuna tuning, 50 Monte Carlo repetitions with refitting) and writes tables into `reports/`:

```powershell
python -m chinese_ml.quality      # quality-class classifier
python -m chinese_ml.train        # policies A/B/C, CV RMSE
python -m chinese_ml.sensitivity  # perturbation sensitivity, Ta:MRT ratio
python -m chinese_ml.interpret    # SHAP
```

| Module | Purpose |
|---|---|
| `config.py` | paths, column names, feature lists and groups |
| `data.py` | loading (GBK) and cleaning of the three class files |
| `preprocessing.py` | missing-data policies A / B / C |
| `quality.py` | data-quality classifier |
| `models.py`, `tune.py`, `train.py` | LightGBM, Optuna search, cross-validation |
| `sensitivity.py`, `evaluate.py`, `interpret.py` | perturbation analysis, statistics, SHAP |

## Key results (see [reports/RESULTS.md](reports/RESULTS.md))
| Policy | RMSE | Ta : MRT | Paper (Global) |
|---|---|---|---|
| A - impute | 0.820 | 1.81 | 2.53 |
| B - keep null MRT | 0.821 | 2.69 | 4.46 |
| C - measured only | 0.848 | 2.35 | 1.90 |

Keeping the rows with a hidden MRT (B) inflates the apparent importance of air temperature compared with measured-only (C), as in the paper. Only the Chinese data was available, so the ASHRAE parts of the paper are not reproduced.
