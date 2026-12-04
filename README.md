# Used-Car Price Prediction: Multi-Source Data Science Pipeline

A modular pipeline that standardizes several used-car datasets and builds price-prediction models.
Each dataset is analysed and cleaned **independently**; nothing is merged yet.

## Project status

| Dataset | Market | Raw data in repo | Analysis + cleaning | Standardized | Modeling |
|---|---|---|---|---|---|
| CarDekho | India (INR) | yes | done | done (train/test split + leakage-safe preprocessing) | stages 1-4 done (baselines, trees, boosting, tuned forests) |
| Bama | Iran (Toman) | yes | done | done (`IRAN_SCHEMA`) | not started |
| Divar | Iran (Toman) | yes (`final2024.csv`, not bundled in the ZIP: 99 MB, place it in `data/raw/divar/`) | done | done (same `IRAN_SCHEMA` as Bama) | not started |
| Cars Database | - | **no** (not in the project archive) | pending | pending | pending |

Cars Database is still pending: put its raw file in `data/raw/cars_db/` and run `python src/data/inspect_data.py cars_db` to get a schema/quality overview, which is the starting point for `clean_cars_db.py`.
Divar can be downloaded with `python src/data/download_divar.py` (needs `kagglehub` and Kaggle credentials) or copied manually.

## Quick start

```bash
pip install -r requirements.txt
python src/data/run_all.py          # inspect, clean, prepare, train (all available datasets)
```

Individual steps:

```bash
python src/data/inspect_data.py [cardekho bama divar cars_db]
python src/data/clean_cardekho.py
python src/data/clean_bama.py
python src/data/clean_divar.py          # needs clean_bama.py first (shared brand map)
python src/preprocessing/prepare_cardekho.py
python src/models/train_cardekho.py [stage1] [stage2] [stage3] [stage4]
python src/data/download_divar.py
```

Notebooks (English reports, executed with outputs) are in `notebooks/`:

| Notebook | Content |
|---|---|
| `01_cardekho/01_pre_split_analysis.ipynb` | EDA, quality audit, cleaning, feature engineering |
| `01_cardekho/02_split_and_preprocessing.ipynb` | Stratified split, train-only preprocessing, leakage proofs |
| `01_cardekho/03_modeling_stage1_baselines.ipynb` | Dummy (median), Linear Regression, Ridge, Lasso |
| `01_cardekho/04_modeling_stage2_trees.ipynb` | Decision Tree, Random Forest, Extra Trees + comparison of the first 7 models |
| `01_cardekho/05_modeling_stage3_boosting_and_final_comparison.ipynb` | Gradient Boosting, HistGradientBoosting, XGBoost, LightGBM, tuned Random Forest / Extra Trees, final comparison of 12 distinct models |
| `02_bama/01_bama_analysis_and_cleaning.ipynb` | Bama analysis, cleaning, standardization, validation |
| `03_divar/01_divar_analysis_and_cleaning.ipynb` | Divar analysis, cleaning, standardization, validation |

## Structure

```
data/raw|interim|processed/<dataset>/   data at each stage (processed/iran, processed/global reserved for merging)
src/data/            load_data, inspect_data, clean_cardekho, clean_bama, standardize, run_all
src/features/        feature_engineering (rule-based features only)
src/preprocessing/   preprocessing (ColumnTransformer, split), prepare_cardekho
src/models/          models (model definitions), evaluate (metrics, CV), train_cardekho
src/visualization/   plotting helpers
outputs/<dataset>/   machine-readable reports (JSON/CSV)
reports/<dataset>/   figures and notebook tables
```

## Key data decisions

**CarDekho** (15,411 raw rows, 15,244 after cleaning)
* 167 rows are duplicates once the row id is ignored (same listing scraped twice); they are removed and saved to `outputs/cardekho/duplicate_rows.csv`.
* 13 odometer values implying more than 100,000 km per year and 2 zero seat counts are set to missing (never filled before the split).
* Brand spelling is canonicalized by most frequent form (`str.title()` would have broken `BMW` and `MG`).
* 80/20 split, `random_state=42`, stratified by price decile (12,195 train / 3,049 test).
* Imputation, scaling and one-hot encoding (rare categories grouped) are fitted on the training set only.
* The target is modeled as `log1p(selling_price)` and reported in rupees.

**Bama** (39,526 raw rows, 29,142 modeling-eligible)
* `year` mixes Jalali and Gregorian values; converted to Gregorian (validated 100% against the legacy clean file).
* `price` mixes cash, installment and negotiable (0) prices, and "purchase order" / "pre-sale" listings; only cash prices of real cars are eligible, the rest are kept with an `exclusion_reason`.
* Engine size mixes liters and cc; zero kilometers are kept for cars up to 3 years old and blanked otherwise.
* 1,350 listings identical except for their link are removed (audit file saved). Price outliers are flagged, not removed.

**Divar** (406,923 raw rows, 339,539 modeling-eligible)
* The file is two scrape waves (March 2022 without `id`, May-June 2024 with `id`) and prices are about 1.9x higher in the second wave for the same brand and model year; `listing_date` is kept and must be used by any model.
* About 400 rows are column-shifted, 18k prices are placeholders (`111111111`), mileage is capped at 500,000, and "before 1366" is a censored year; all are flagged or excluded, never invented.
* `Brand` is a free-text title; the brand is extracted by matching Bama's brand list (plus aliases), giving the same English key as Bama.
* Duplicates removed: 74 exact, 795 by id, 10,213 reposted listings (audit file saved). Output tables are gzip-compressed CSVs.
* Most listings (87%) have no selling method; they are treated as the default listing price and marked `price_type = Unspecified`.

## CarDekho modeling results (test set, 3,049 cars)

| Model | MAE (INR) | RMSE (INR) | R² | RMSLE | Median error |
|---|---|---|---|---|---|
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

(The tuned Random Forest search re-selected the original Random Forest settings, so it is the same model and is not listed twice.)

* Boosting is about 15% better than the linear models and about 5% better than the Random Forest on MAE. XGBoost, LightGBM, Gradient Boosting, HistGradientBoosting and tuned Extra Trees **cannot be separated** by the test set (paired bootstrap).
* Lower tree R² and higher RMSE are caused by one ₹39.5M car in the test set that no tree model can extrapolate to; without that single car, boosting reaches R² 0.944-0.955 against 0.915 for the linear models.
* Hyperparameter searches are small (12 random draws for boosting, 8 for forests) and some chosen values sit at grid edges.

## Reproducibility

Fixed seeds (`random_state=42`), no hidden state, all fitted preprocessing lives inside sklearn pipelines.
Trained model objects are not stored (Random Forest / Extra Trees files are large); metrics, predictions and importances
are stored in `outputs/cardekho/modeling/` and rebuilt by `train_cardekho.py`.
