# Used-Car Price Prediction — Multi-Source Pipeline

A reproducible, source-wise pipeline for used-car listing inspection, cleaning, standardization and price modeling. Datasets are cleaned independently; no cross-market merge is performed.

## Dataset status

| Dataset | Market | Raw data | Cleaning | Modeling |
|---|---|---:|---:|---:|
| CarDekho | India (INR) | Included | Implemented | Baseline/tree/boosting benchmark |
| Bama | Iran (Toman) | Included in the existing project | Implemented | Not yet implemented |
| Divar | Iran (Toman) | `data/raw/divar/final2024.csv` | Implemented | Temporal benchmark: CatBoost, LightGBM, XGBoost |
| Cars Database | - | Not supplied | Pending | Pending |

The Divar source file contains 406,923 rows and 19 columns. It includes a March 2022 scrape wave and a May–June 2024 scrape wave. The supplied source file is placed at `data/raw/divar/final2024.csv`.

## Quick start

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
python apply_bama_patch.py
python src/data/run_all.py
```

`apply_bama_patch.py` applies the multi-reason exclusion audit and fixed reference-date policy to the existing `src/data/clean_bama.py`. Run it once after overlaying this update bundle.

The pipeline:
1. Inspects the available raw datasets.
2. Cleans CarDekho and Bama when their raw files are present.
3. Cleans Divar only when its raw file and the shared Bama brand map are available.
4. Prepares the CarDekho train/test matrices and runs its model benchmark.
5. Runs Divar temporal modeling after successful Divar cleaning.
6. Skips unavailable sources instead of terminating the entire run.

Run individual steps:

```bash
python src/data/inspect_data.py
python src/data/clean_cardekho.py
python src/data/clean_bama.py
python src/data/clean_divar.py
python src/preprocessing/prepare_cardekho.py
python src/models/train_cardekho.py
python src/models/train_divar.py
```

## Divar data decisions

### Duplicate policy

The previous content-based rule removed records that matched on all fields except `id`, `title` and `time`. This could delete distinct cars with identical observed attributes, especially in the 2022 wave where IDs are absent.

The revised policy is conservative:

- Remove exact full-row duplicates.
- For repeated non-null listing IDs, retain the latest timestamp.
- Do not delete content-similar rows without IDs. Export them to `outputs/divar/possible_content_duplicates_retained.csv.gz` for manual review.
- Export actual removed rows to `outputs/divar/duplicate_rows_removed.csv.gz`.

### Price eligibility

`Cash and Installment`, `Installment`, `Negotiable` and `Hidden` are not treated as directly comparable cash sale prices. They are excluded from the modeling target. Missing selling method remains `Unspecified`; an otherwise valid positive price can remain eligible, but the model receives the `price_type` feature.

Placeholder prices (repeated-digit values), non-positive prices and prices below the configured plausibility floor are not used as targets. Price outliers are flagged rather than automatically removed.

### Multiple exclusion reasons

All applicable exclusion reasons are retained as a `|`-separated string, rather than allowing a later condition to overwrite an earlier reason. Each row remains auditable.

### Reference date and vehicle age

Divar vehicle age is measured at the listing date (`listing_date - model_year`), not at the date the script happens to run. If a listing timestamp is missing, the fixed fallback date is `2026-12-31`. Bama has no listing timestamp in its current schema and uses the same fixed reference year, 2026. This prevents outputs changing merely because the pipeline is run in a different calendar year.

### Temporal validation

The two Divar scrape waves have different price levels. They are not randomly mixed into one split.

The primary Divar benchmark uses eligible 2024 listings only, sorted by listing date:
- earliest 70% of distinct dates: training;
- next 15%: validation and model selection;
- latest 15%: untouched temporal test.

The 2022 wave is kept out of the primary model fit and summarized separately in `wave_price_drift.csv`. This is a within-2024 temporal evaluation, not proof of generalization to future years or other Iranian marketplaces.

The script reports MAE, RMSE, R², MAPE and median absolute percentage error. It also reports error by actual-price quantile in `error_by_price_quantile.csv`.

## CarDekho model comparison

The existing reported CarDekho test-set results are:

| Model | MAE (INR) | RMSE (INR) | R² |
|---|---:|---:|---:|
| Linear Regression | 118,807 | 449,375 | 0.826 |
| Ridge | 118,733 | 448,666 | 0.827 |
| Lasso | 118,758 | 447,647 | 0.828 |
| Decision Tree | 124,127 | 605,181 | 0.685 |
| Random Forest | 104,583 | 548,402 | 0.742 |
| Extra Trees | 105,965 | 538,568 | 0.751 |
| Gradient Boosting | 101,968 | 483,160 | 0.799 |
| HistGradientBoosting | 101,673 | 506,863 | 0.779 |
| XGBoost | **99,790** | 497,496 | 0.787 |
| LightGBM | 101,022 | 500,807 | 0.784 |

XGBoost has the lowest reported MAE. Gradient Boosting, HistGradientBoosting, LightGBM and XGBoost are relatively close; the previous paired-bootstrap analysis did not establish a statistically clear separation among the leading boosting models. Linear Regression has the highest R² in this table, but its MAE is materially worse.

**Divar recommendation:** benchmark XGBoost and LightGBM, and add CatBoost because Divar contains high-cardinality categorical features such as brand, model and location. Do not copy CarDekho's winner without evaluation: the Divar script selects by validation MAE and reports the final score on a later, untouched date window.

The historical CarDekho table above is a previously reported result, not a result produced by the new standalone `train_cardekho.py` script. The script creates a fresh benchmark from the prepared train/test files and saves its own metrics.

## Outputs

- `data/interim/<dataset>/`: cleaned and standardized datasets.
- `data/processed/cardekho/`: train/test split and encoded arrays.
- `outputs/cardekho/modeling/`: CarDekho benchmark metrics and predictions.
- `outputs/divar/`: cleaning reports, duplicate audits and outlier reports.
- `outputs/divar/modeling/`: temporal validation/test metrics, predictions, price-bin errors and wave drift.

## Notes

- `data/raw/divar/final2024.csv` is approximately 99 MB uncompressed. Keep the original file unchanged.
- The `Cars Database` cleaning script is still a placeholder; the pipeline explicitly skips it until its schema and cleaning logic are implemented.
- Install packages from `requirements.txt` to enable all three Divar boosting implementations. Optional model imports are skipped with a clear message if a package is unavailable.
