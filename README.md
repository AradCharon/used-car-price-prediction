# Used-Car Price Prediction Across Multiple Markets

A reproducible data science and machine learning project for analyzing used-car markets and predicting advertised vehicle prices across three independent datasets:

- **CarDekho — India**
- **Bama — Iran**
- **Divar — Iran**

The project combines data quality assessment, exploratory data analysis, advanced statistical methods, feature engineering, and machine learning model evaluation. Its broader objective is to investigate how vehicle characteristics relate to asking prices and establish a consistent methodology for studying different automotive markets.

> **Current project status**
>
> - **CarDekho:** Multi-stage machine learning experiments completed, including baseline models, tree-based methods, boosting algorithms, hyperparameter tuning, and statistical model comparison.
> - **Bama:** Data preparation and advanced statistical analysis completed.
> - **Divar:** Data preparation and advanced statistical and temporal-distribution analysis completed.
> - **Next phase:** Machine learning modeling on the Iranian datasets, followed by market-specific evaluation and cross-market comparison.

---

## Table of Contents

1. [Research Objective](#research-objective)
2. [Project Overview](#project-overview)
3. [Dataset Status](#dataset-status)
4. [Repository Structure](#repository-structure)
5. [Environment Setup](#environment-setup)
6. [Data Placement](#data-placement)
7. [Running the Project](#running-the-project)
8. [Notebook Guide](#notebook-guide)
9. [CarDekho Modeling Methodology](#cardekho-modeling-methodology)
10. [CarDekho Experimental Results](#cardekho-experimental-results)
11. [Model Interpretation and Statistical Comparison](#model-interpretation-and-statistical-comparison)
12. [Statistical Analysis of Iranian Markets](#statistical-analysis-of-iranian-markets)
13. [Reproducibility](#reproducibility)
14. [Limitations and Future Work](#limitations-and-future-work)
15. [Tests](#tests)
16. [License and Data Rights](#license-and-data-rights)

---

## Research Objective

Used-car prices are influenced by multiple factors, including vehicle age, mileage, engine specifications, brand reputation, model, transmission, condition, and market-specific characteristics.

The primary objectives of this project are:

1. Investigate the statistical relationship between vehicle characteristics and advertised prices.
2. Identify data quality issues, missing values, invalid observations, and potential outliers.
3. Develop and compare machine learning models for used-car price prediction.
4. Evaluate model performance using complementary regression metrics.
5. Investigate differences in price distributions and vehicle characteristics across markets.
6. Establish a reproducible framework that can be extended to additional datasets and markets.

### Multi-market research design

The three datasets are processed independently.

Their price targets are not pooled because they represent different currencies, economic environments, listing mechanisms, and market conditions.

In particular, a model trained on the Indian market is not assumed to generalize to Iran. Each market requires its own preprocessing, feature engineering, model training, and evaluation.

The current machine learning experiments are focused on CarDekho. The Iranian datasets are currently covered by data preparation and statistical analysis workflows.

---

## Project Overview

<|-- --> 

| Component | Description | Status |
|---|---|---|
| Data quality assessment | Missing values, invalid records, descriptive statistics and outlier diagnostics | Implemented |
| Exploratory data analysis | Price distributions, feature relationships and market characteristics | Implemented |
| Statistical analysis | Correlations, non-parametric tests and effect sizes | Implemented |
| Temporal analysis | Comparison of different Divar data collection waves | Implemented |
| Feature engineering | Construction and transformation of predictive features | Implemented for CarDekho |
| Machine learning | Regression, tree ensembles and boosting models | Implemented for CarDekho |
| Hyperparameter tuning | Cross-validation-based model optimization | Implemented for CarDekho |
| Model comparison | Multi-metric ranking and paired bootstrap analysis | Implemented for CarDekho |
| Iranian-market modeling | Training and evaluating models on Bama and Divar | Planned |
| Cross-market comparison | Comparing market-specific predictive behavior | Planned |

**Price definition:** All target prices represent advertised asking prices extracted from listings. They should not be interpreted as verified final transaction prices.

---

## Dataset Status

| Dataset | Market | Currency | Data preparation | Advanced analysis | Machine learning |
|---|---|---|---|---|---|
| CarDekho | India | INR | Completed | Completed | Completed |
| Bama | Iran | Toman | Completed | Completed | Planned |
| Divar | Iran | Toman | Completed | Completed | Planned |

### CarDekho

The CarDekho dataset is used as the primary machine learning benchmark in the current project.

The current modeling workflow contains:

- 15,244 observations
- 12,195 training observations
- 3,049 held-out test observations
- 15 initial predictive features
- 129 features after preprocessing and one-hot encoding

### Bama

The Bama dataset is used to investigate the Iranian used-car market through listing-level characteristics.

The analysis focuses on:

- Data completeness and quality
- Price distributions
- Brand and model differences
- Vehicle age and mileage
- Geographic differences
- Transmission and body-condition categories
- Statistical significance and effect sizes

### Divar

The Divar dataset provides an additional perspective on the Iranian market.

Its analysis includes two separate data collection waves, allowing the investigation of differences in price and feature distributions between the available periods.

The temporal analysis is descriptive and does not, by itself, establish causal price changes or inflation-adjusted market appreciation.

---

## Repository Structure

```text
used-car-price-prediction/
│
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
│
├── data/
│   ├── raw/
│   │   ├── cardekho/
│   │   ├── bama/
│   │   └── divar/
│   │
│   ├── interim/
│   │   ├── cardekho/
│   │   ├── bama/
│   │   └── divar/
│   │
│   └── processed/
│
├── docs/
│   ├── METHODOLOGY.md
│   └── PROJECT_STRUCTURE.md
│
├── notebooks/
│   ├── 01_data_quality/
│   ├── 02_market_analysis/
│   ├── 03_preprocessing/
│   └── 04_modeling/
│
├── outputs/
│   └── cardekho/
│       └── modeling/
│
├── reports/
│
├── src/
│   ├── analysis/
│   ├── data/
│   ├── features/
│   ├── models/
│   ├── preprocessing/
│   └── visualization/
│
└── tests/
```

For a detailed explanation of the repository organization, see [`docs/PROJECT_STRUCTURE.md`](docs/PROJECT_STRUCTURE.md).

---

## Environment Setup

Python 3.10 or newer is recommended.

### 1. Clone the repository

```bash
git clone https://github.com/AradCharon/used-car-price-prediction.git
cd used-car-price-prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**

```powershell
.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Register a Jupyter kernel

```bash
python -m ipykernel install --user \
    --name used-car-price \
    --display-name "Python (Used Car Price)"
```

---

## Data Placement

The expected raw dataset paths are:

| Dataset | Expected file |
|---|---|
| CarDekho | `data/raw/cardekho/cardekho.csv` |
| Bama | `data/raw/bama/bama_ml_dataset.csv` |
| Divar | `data/raw/divar/final2024.csv` |

The repository working copy also contains intermediate and standardized data artifacts.

**Important notes:**

- Raw and derived datasets are generally excluded from Git to avoid committing large files or data that may be subject to redistribution restrictions.
- The standardized Divar dataset is available under `data/interim/divar/` in the supplied project snapshot.
- Rebuilding the Divar cleaning workflow from scratch requires the original raw CSV.
- Keep the original data files in their expected local directories.
- Verify the source-specific data usage and redistribution terms before publishing any dataset.

---

## Running the Project

Run commands from the repository root.

The following commands describe the intended workflow. Availability of individual scripts depends on the current repository snapshot.

### 1. Inspect the datasets

```bash
python src/data/inspect_data.py cardekho bama
```

For Divar, if the original raw data is available:

```bash
python src/data/inspect_data.py divar
```

### 2. Clean and standardize the datasets

```bash
python src/data/clean_cardekho.py
python src/data/clean_bama.py
python src/data/clean_divar.py
```

### 3. Prepare CarDekho modeling data

```bash
python src/preprocessing/prepare_cardekho.py
```

This stage is intended to perform feature preparation, preprocessing, and deterministic train/test splitting.

### 4. Train CarDekho models

```bash
python src/models/train_cardekho.py
```

Individual stages can be executed separately when supported by the script:

```bash
python src/models/train_cardekho.py stage1
python src/models/train_cardekho.py stage2
python src/models/train_cardekho.py stage3
```

### 5. Run the notebooks

```bash
jupyter lab
```

Open the relevant notebooks from the repository root.

---

## Notebook Guide

The current research workflow is organized into data quality assessment, market analysis, preprocessing, and modeling.

| Notebook | Main purpose |
|---|---|
| `02_divar_advanced_statistical_analysis.ipynb` | Advanced statistical and temporal analysis of Divar |
| `02_bama_advanced_statistical_analysis.ipynb` | Advanced statistical analysis of Bama |
| `03_modeling_stage1_baselines.ipynb` | Baseline and linear regression models |
| `04_modeling_stage2_trees.ipynb` | Decision Tree, Random Forest and Extra Trees |
| `05_modeling_stage3_boosting_and_final_comparison.ipynb` | Boosting algorithms, model tuning, final comparison and statistical evaluation |

The notebooks should be executed in the appropriate order, with the required data files available locally.

---

## CarDekho Modeling Methodology

The CarDekho modeling workflow follows a multi-stage experimental design.

### Data splitting

The current experiment uses:

- 80/20 train/test split
- `random_state=42`
- 12,195 training observations
- 3,049 test observations

The held-out test set is reserved for final evaluation. Model selection and hyperparameter optimization are performed using training data.

### Preprocessing

The preprocessing pipeline includes:

**Numerical features**
- Median imputation
- Standard scaling

**Categorical features**
- Most-frequent-value imputation
- One-hot encoding
- `min_frequency=10`
- Handling of previously unseen categories

The preprocessing steps are fitted within the training pipeline to reduce the risk of data leakage.

After preprocessing, the initial 15 features are transformed into 129 model-ready features.

### Target transformation

The target variable, `selling_price`, is transformed using:

```python
np.log1p(selling_price)
```

Predictions are inverse-transformed before calculating price-scale evaluation metrics.

This transformation helps reduce the influence of the highly skewed price distribution during model fitting.

### Model development stages

| Stage | Models and methods |
|---|---|
| Stage 1 | Dummy Regressor, Linear Regression, Ridge, Lasso |
| Stage 2 | Decision Tree, Random Forest, Extra Trees |
| Stage 3 | Gradient Boosting, HistGradientBoosting, XGBoost, LightGBM |
| Final evaluation | Hyperparameter tuning, multi-metric ranking and paired bootstrap comparison |

In total, **12 distinct model configurations** are included in the final comparison.

---

## CarDekho Experimental Results

The following results summarize the current CarDekho experiments on the 3,049-observation held-out test set.

The values are rounded where appropriate.

### Model performance

| Model | Test MAE (INR) | Test RMSLE |
|---|---:|---:|
| Linear Regression | ~118,807 | ~0.184 |
| Ridge | ~118,733 | ~0.184 |
| Lasso | ~118,758 | ~0.184 |
| Random Forest | ~105,965 | ~0.1829 |
| Extra Trees | ~105,965 | ~0.1829 |
| Extra Trees (tuned) | ~101,107 | ~0.1676 |
| Gradient Boosting | ~102,000 | ~0.1666 |
| HistGradientBoosting | ~101,673 | ~0.167 |
| XGBoost | ~99,800 | ~0.1648 |
| LightGBM | ~101,022 | ~0.166 |

The baseline Dummy Regressor performs substantially worse than the trained regression models and is mainly useful as a reference point.

### Main observations

1. Linear models provide a meaningful improvement over the baseline, but tree ensembles and boosting methods achieve lower prediction errors.
2. Hyperparameter tuning substantially improves Extra Trees generalization and reduces its initial overfitting behavior.
3. Boosting methods achieve competitive performance, with XGBoost recording the lowest test MAE among the reported configurations.
4. The leading boosting models have relatively close performance, so the numerical advantage of one model should not automatically be interpreted as a decisive statistical advantage.
5. RMSE and R² are sensitive to unusually expensive vehicles in the test set, making it important to interpret them alongside MAE and RMSLE.

**Interpretation:** XGBoost is the strongest candidate based on the current multi-metric evaluation, but the available paired-bootstrap results do not establish that it is statistically superior to every other leading boosting model.

---

## Model Interpretation and Statistical Comparison

### Overfitting analysis

The initial Extra Trees configuration showed a substantial difference between training and test errors.

Its training MAE was approximately 4,600 INR, while the test MAE was approximately 105,965 INR. This indicated that the model was fitting the training observations too closely.

After hyperparameter tuning:

- Test MAE decreased to approximately 101,107 INR.
- Test RMSLE decreased from approximately 0.1829 to 0.1676.
- Training MAE increased to approximately 64,800 INR.
- The train-to-test MAE ratio decreased from approximately 22.8 to 1.6.

This behavior indicates a more balanced fit and improved generalization.

### Extreme-price observations

The test set contains an unusually expensive vehicle priced at approximately ₹39.5 million, while the second-highest observation is approximately ₹9.2 million.

Only 31 of the 3,049 test observations have prices above ₹5 million.

Such observations can strongly influence squared-error-based metrics, particularly RMSE and R².

Tree-based models also have limited extrapolation capability beyond the price ranges represented in their training data.

For this reason, model evaluation should consider both overall performance and behavior on
