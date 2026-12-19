# Data directory

The project uses three independent datasets:

- **CarDekho**: Indian used-car listings; expected raw path: `data/raw/cardekho/cardekho.csv`.
- **Bama**: Iranian used-car listings; expected raw path: `data/raw/bama/bama_ml_dataset.csv`.
- **Divar**: Iranian used-car listings; expected raw path for a fresh cleaning run: `data/raw/divar/final2024.csv`.

The delivery archive contains the data artifacts available in the working project at packaging time. Raw and derived data are excluded from Git by `.gitignore` to avoid committing large or licensed datasets. Keep your local data files in place when running notebooks. Do not publish a dataset unless you have permission to redistribute it.

Generated stages:

- `raw/`: source files as received.
- `interim/`: cleaned and standardized tables.
- `processed/`: feature-engineered data and train/test splits.

Do not edit source data in place. Cleaning scripts write new artifacts under `interim/` and reports under `outputs/`.
