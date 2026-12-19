# Used-Car Price Prediction Across Multiple Markets

A reproducible data-science project for quality assessment, market analysis and used-car asking-price modeling across three independent datasets: **CarDekho (India)**, **Bama (Iran)** and **Divar (Iran)**.

> **Project status:** CarDekho has a multi-stage model comparison. Bama and Divar have cleaning/standardization workflows and advanced statistical-analysis notebooks. Modeling on the Iranian datasets is a planned next phase and is not claimed as completed in the current repository snapshot.

## Contents

- [Research objective](#research-objective)
- [Dataset status](#dataset-status)
- [Repository structure](#repository-structure)
- [Environment setup](#environment-setup)
- [Data placement](#data-placement)
- [Run the project](#run-the-project)
- [Notebook guide](#notebook-guide)
- [Modeling protocol](#modeling-protocol)
- [Current CarDekho results](#current-cardekho-results)
- [Statistical-analysis methods](#statistical-analysis-methods)
- [Reproducibility and limitations](#reproducibility-and-limitations)

## Research objective

The project investigates how listing attributes relate to used-car asking prices and evaluates machine-learning methods for price prediction. The longer-term objective is to compare predictive behavior across markets while respecting their different currencies, listing mechanisms, feature schemas and economic conditions.

The three datasets are deliberately processed **independently**. INR and toman prices are not pooled into one target, and a model trained on the Indian market is not assumed to generalize to Iran without retraining and evaluation.

## Dataset status

| Dataset | Market / currency | Data preparation | Advanced analysis | Modeling |
|---|---|---|---|---|
| CarDekho | India / INR | Implemented | EDA and preprocessing notebooks | 12 distinct model configurations compared |
| Bama | Iran / toman | Implemented | Advanced statistical analysis notebook | Not yet implemented in the supplied workflow |
| Divar | Iran / toman | Implemented; raw scrape file may need to be supplied separately | Advanced statistical and two-wave drift analysis | Not yet implemented in the supplied workflow |

**Price definition:** targets represent advertised asking prices. They are not verified transaction prices.

## Repository structure

```text
used-car-price-prediction/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
├── data/
│   ├── raw/                  # Source datasets (local; excluded from Git)
│   ├── interim/              # Cleaned and standardized datasets
│   └── processed/            # Feature-engineered and split modeling tables
├── docs/
│   ├── METHODOLOGY.md
│   └── PROJECT_STRUCTURE.md
├── notebooks/
│   ├── 01_data_quality/
│   ├── 02_market_analysis/
│   ├── 03_preprocessing/
│   └── 04_modeling/
├── outputs/                  # Machine-readable experiment outputs
├── reports/                  # Figures and report assets
├── src/
│   ├── analysis/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── preprocessing/
│   └── visualization/
└── tests/
```

A detailed folder-by-folder explanation is available in [`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md).

## Environment setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
```

Activate the environment:

```bash
# Windows PowerShell
.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Register a Jupyter kernel:

```bash
python -m ipykernel install --user --name used-car-price --display-name "Python (Used Car Price)"
```

## Data placement

Expected raw paths:

| Dataset | Expected file |
|---|---|
| CarDekho | `data/raw/cardekho/cardekho.csv` |
| Bama | `data/raw/bama/bama_ml_dataset.csv` |
| Divar | `data/raw/divar/final2024.csv` |

The supplied archive contains the local data artifacts available in the working copy. The raw Divar source file is not included in the original project snapshot; a standardized Divar table is present under `data/interim/divar/` and can be used by the advanced research notebook. To regenerate Divar cleaning from scratch, supply the original raw CSV at the path above.

Raw and derived datasets are excluded from Git by default because they may be large or subject to source-specific redistribution terms. Keep local data files in your working copy. Do not publish data unless redistribution is permitted.

## Run the project

Run commands from the repository root.

### 1. Inspect source datasets

```bash
python src/data/inspect_data.py cardekho bama
```

If the raw Divar file is available:

```bash
python src/data/inspect_data.py divar
```

### 2. Clean and standardize

```bash
python src/data/clean_cardekho.py
python src/data/clean_bama.py
```

Divar requires the raw source CSV and the Bama brand map:

```bash
python src/data/clean_divar.py
```

### 3. Prepare CarDekho modeling data

```bash
python src/preprocessing/prepare_cardekho.py
```

This step performs deterministic feature engineering and creates the train/test split and preprocessing artifacts.

### 4. Train CarDekho models

Run all stages:

```bash
python src/models/train_cardekho.py
```

Or run a single stage:

```bash
python src/models/train_cardekho.py stage1
python src/models/train_cardekho.py stage2
python src/models/train_cardekho.py stage3
python src/models/train_cardekho.py stage4
```

Stage 1 contains baseline and linear models; Stage 2 adds tree ensembles; Stage 3 adds boosting; Stage 4 tunes Random Forest and Extra Trees.

### 5. Run the notebooks

```bash
jupyter lab
```

Open notebooks from the repository root. Notebooks locate the project root by finding the `src/` directory.

## Notebook guide

| Notebook | Purpose |
|---|---|
| `01_data_quality/cardekho_pre_split_analysis.ipynb` | CarDekho quality audit, EDA, cleaning decisions and feature exploration |
| `01_data_quality/bama_cleaning_and_standardization.ipynb` | Bama data audit, cleaning and standardization |
| `01_data_quality/divar_cleaning_and_standardization.ipynb` | Divar data audit, cleaning and standardization |
| `02_market_analysis/bama_advanced_statistical_analysis.ipynb` | Bama missingness, distributions, robust outliers, associations, brand/model and geographic comparisons |
| `02_market_analysis/divar_advanced_statistical_analysis.ipynb` | Divar market analysis, temporal waves and distribution-shift diagnostics |
| `03_preprocessing/cardekho_split_and_preprocessing.ipynb` | CarDekho train/test split, preprocessing and leakage checks |
| `04_modeling/cardekho_stage1_baselines.ipynb` | Dummy, Linear Regression, Ridge and Lasso |
| `04_modeling/cardekho_stage2_tree_models.ipynb` | Decision Tree, Random Forest and Extra Trees |
| `04_modeling/cardekho_stage3_boosting_and_final_comparison.ipynb` | Boosting, tuned ensembles, model ranking and paired bootstrap comparison |

## Modeling protocol

The CarDekho workflow uses:

- A fixed 80/20 train/test split with `random_state=42` and target-price stratification.
- Train-only imputation, scaling and one-hot encoding inside scikit-learn pipelines.
- A `log1p(selling_price)` target transformation, inverse-transformed before reporting price-scale metrics.
- Cross-validation and hyperparameter search on the training data.
- A held-out test set for final evaluation.
- Multiple complementary metrics: MAE, RMSE, R², RMSLE, MAPE and median absolute percentage error.

Full methodological notes and interpretation cautions are documented in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Current CarDekho results

The following are the metrics recorded in the supplied experiment outputs for the 3,049-row test set. They are included as **previously recorded results**, not as results independently rerun during packaging.

| Model | Test MAE (INR) | Test RMSE (INR) | Test R² | Test RMSLE | Median APE |
|---|---:|---:|---:|---:|---:|
| Dummy (Median) | 410,473 | 1,102,276 | -0.044 | 0.685 | 37.2% |
| Linear Regression | 118,807 | 449,375 | 0.826 | 0.184 | 11.1% |
| Ridge | 118,733 | 448,666 | 0.827 | 0.184 | 11.1% |
| Lasso | 118,758 | 447,647 | 0.828 | 0.184 | 11.1% |
| Decision Tree | 124,127 | 605,181 | 0.685 | 0.190 | 10.9% |
| Random Forest | 104,583 | 548,402 | 0.742 | 0.169 | 9.9% |
| Extra Trees | 105,965 | 538,568 | 0.751 | 0.183 | 10.1% |
| Extra Trees (tuned) | 101,107 | 555,905 | 0.734 | 0.168 | 9.6% |
| Gradient Boosting | 101,968 | 483,160 | 0.799 | 0.165 | 9.9% |
| HistGradientBoosting | 101,673 | 506,863 | 0.779 | 0.167 | 9.7% |
| XGBoost | 99,790 | 497,496 | 0.787 | 0.165 | 9.8% |
| LightGBM | 101,022 | 500,807 | 0.784 | 0.166 | 9.7% |

XGBoost has the lowest recorded test MAE and the best average rank across the selected metrics. Paired-bootstrap analysis in the experiment notebook reports that the leading boosting models are not cleanly distinguishable from one another on this test sample. A single very expensive test car also has a substantial effect on RMSE and R² for tree-based models.

## Statistical-analysis methods

- Missingness summaries and numeric descriptive statistics.
- Median Absolute Deviation (MAD) robust outlier flags.
- Spearman rank correlations and Benjamini-Hochberg FDR correction.
- Mann-Whitney and Kruskal-Wallis non-parametric tests.
- Cliff's delta as an effect-size measure.
- Population Stability Index (PSI) for feature-distribution shift.
- Brand, model, city, district, age and mileage group summaries.

PSI is a descriptive distribution-shift diagnostic; it does not, by itself, establish concept drift. Divar's nominal 2022-vs-2024 price differences are not inflation-adjusted real-price estimates.

## Reproducibility and limitations

- Random seeds are fixed where applicable (`42`).
- Preprocessing is fitted within training folds to avoid leakage.
- Existing output tables and figures are retained as prior artifacts; delete them if you want to force a completely fresh run.
- The model scripts can use cached stage outputs when requested by notebook code. Remove the corresponding `outputs/cardekho/modeling/stage*/` folders to force retraining.
- Hyperparameter searches are finite and relatively small; they do not guarantee global optimality.
- No Iranian-market model training or cross-market transfer result is claimed yet.
- The package was structurally assembled and syntax-checked; model training and full notebook execution are intentionally left to the user.

## Tests

Run lightweight helper tests with:

```bash
pip install pytest
pytest
```

## License and data rights

No license is declared in this repository snapshot. Before publishing, choose a license for your original code and verify that each source dataset may legally be redistributed. Dataset ownership and redistribution rights may differ from the code license.
