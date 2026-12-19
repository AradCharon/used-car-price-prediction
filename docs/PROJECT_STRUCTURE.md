# Project structure and workflow

```text
used-car-price-prediction/
├── configs/                  # Dataset-specific configuration placeholders and conventions
├── data/                     # Raw, interim and processed local datasets
├── docs/                     # Project and methodology documentation
├── notebooks/
│   ├── 01_data_quality/      # Initial quality audits and cleaning reports
│   ├── 02_market_analysis/   # Advanced statistical analysis of Bama and Divar
│   ├── 03_preprocessing/     # CarDekho split and leakage-safe preprocessing
│   └── 04_modeling/          # CarDekho model experiments and final comparison
├── outputs/                  # Machine-readable generated results (local)
├── reports/                  # Figures and report assets
├── src/
│   ├── analysis/             # Reusable statistical-analysis functions
│   ├── data/                 # Loading, cleaning and standardization
│   ├── features/             # Deterministic feature engineering
│   ├── models/               # Estimators, training and evaluation
│   ├── preprocessing/        # Splits and sklearn preprocessing pipelines
│   └── visualization/       # Shared plotting functions
└── tests/                    # Lightweight unit tests
```

## Dataset workflow

1. Place source files in `data/raw/<dataset>/`.
2. Run the corresponding inspection and cleaning scripts.
3. Generate standardized/interim tables.
4. Run market-analysis notebooks for Bama and Divar.
5. Generate the CarDekho feature table and train/test split.
6. Run model stages in order; compare models only on the held-out test set after model selection.

CarDekho, Bama and Divar are processed independently. The project does not concatenate their prices into a common target because the markets, currencies, data-generating processes and feature definitions differ.
