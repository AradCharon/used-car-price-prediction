import json
import sys
from pathlib import Path
import pandas as pd
from load_data import (
    load_dataset, validate_schema, EXPECTED_COLUMNS, BAMA_EXPECTED_COLUMNS,
    DIVAR_EXPECTED_COLUMNS
)

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATASETS = ["cardekho", "bama", "divar", "cars_db"]
EXPECTED = {
    "cardekho": EXPECTED_COLUMNS,
    "bama": BAMA_EXPECTED_COLUMNS,
    "divar": DIVAR_EXPECTED_COLUMNS,
}

def inspect_dataset(name):
    output = ROOT / "outputs" / name
    output.mkdir(parents=True, exist_ok=True)

    df, source_path = load_dataset(name)
    expected = EXPECTED.get(name)
    schema = validate_schema(df, expected) if expected else {
        "missing_expected_columns": [],
        "extra_columns": [],
        "column_order": list(df.columns),
        "note": "No predefined schema for this source; columns are discovered from the file.",
    }

    overview = {
        "source_file": str(source_path),
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "memory_mb": round(float(df.memory_usage(deep=True).sum() / 1024**2), 3),
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_cells": int(df.isna().sum().sum()),
        "missing_percentage": round(float(df.isna().sum().sum() / df.size * 100), 3),
        "schema": schema,
        "dtypes": {key: str(value) for key, value in df.dtypes.items()},
    }

    (output / "data_overview.json").write_text(
        json.dumps(overview, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )
    df.isna().sum().rename("missing_count").to_csv(output / "missing_values.csv")
    df.describe(include="all").transpose().to_csv(output / "descriptive_statistics.csv")
    df.head(20).to_csv(output / "raw_sample.csv", index=False)

    print(json.dumps(overview, indent=4, ensure_ascii=False))

def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    names = argv if argv else DEFAULT_DATASETS
    for name in names:
        try:
            print(f"\n=== {name} ===")
            inspect_dataset(name)
        except FileNotFoundError as error:
            print(f"Skipped {name}: {error}")

if __name__ == "__main__":
    main()
