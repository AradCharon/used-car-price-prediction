from pathlib import Path
import json
import numpy as np
import pandas as pd
from load_data import load_data, EXPECTED_COLUMNS
from standardize import canonicalize_case

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim" / "cardekho"
OUTPUT = ROOT / "outputs" / "cardekho"
INTERIM.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)

NUMERIC_COLUMNS = [
    "vehicle_age", "km_driven", "mileage", "engine",
    "max_power", "seats", "selling_price"
]
CATEGORICAL_COLUMNS = [
    "car_name", "brand", "model", "seller_type",
    "fuel_type", "transmission_type"
]
NON_NEGATIVE_COLUMNS = ["vehicle_age", "km_driven"]
POSITIVE_COLUMNS = ["mileage", "engine", "max_power", "seats", "selling_price"]
IDENTIFIER_COLUMNS = ["source_row_id"]
MAX_KM_PER_YEAR = 100000

def content_columns(data):
    return [column for column in data.columns if column not in IDENTIFIER_COLUMNS]

def clean_data(df):
    data = df.copy()
    data.columns = [str(column).strip().lower() for column in data.columns]

    for column in CATEGORICAL_COLUMNS:
        data[column] = data[column].astype("string").str.strip()
        data[column] = data[column].replace("", pd.NA)
        data[column] = canonicalize_case(data[column])

    for column in NUMERIC_COLUMNS:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    subset = content_columns(data)
    duplicate_mask = data.duplicated(subset=subset, keep="first")
    duplicate_count = int(duplicate_mask.sum())
    duplicate_rows = data.loc[data.duplicated(subset=subset, keep=False)].sort_values(subset).copy()
    data = data.loc[~duplicate_mask].copy()

    invalid_report = {}
    for column in NON_NEGATIVE_COLUMNS:
        mask = data[column].notna() & (data[column] < 0)
        invalid_report[column] = int(mask.sum())
        data.loc[mask, column] = np.nan

    for column in POSITIVE_COLUMNS:
        mask = data[column].notna() & (data[column] <= 0)
        invalid_report[column] = int(mask.sum())
        data.loc[mask, column] = np.nan

    km_per_year = data["km_driven"] / data["vehicle_age"].clip(lower=1)
    implausible_km = km_per_year > MAX_KM_PER_YEAR
    implausible_km_count = int(implausible_km.sum())
    implausible_km_rows = data.loc[implausible_km].copy()
    data.loc[implausible_km, "km_driven"] = np.nan

    missing_before_drop = data.isna().sum().to_dict()

    invalid_target = data["selling_price"].isna()
    removed_invalid_target = int(invalid_target.sum())
    data = data.loc[~invalid_target].copy()

    data = data.reset_index(drop=True)

    report = {
        "rows_before_cleaning": int(len(df)),
        "duplicate_definition": "identical on every column except source_row_id",
        "exact_duplicates_removed": duplicate_count,
        "duplicate_rows_saved": int(len(duplicate_rows)),
        "rows_after_duplicate_removal": int(len(df) - duplicate_count),
        "non_positive_values_converted_to_missing": invalid_report,
        "implausible_km_rule": f"km_driven / max(vehicle_age, 1) > {MAX_KM_PER_YEAR}",
        "implausible_km_converted_to_missing": implausible_km_count,
        "implausible_km_rows": implausible_km_rows[
            [column for column in ["source_row_id", "car_name", "vehicle_age", "km_driven", "selling_price"] if column in implausible_km_rows.columns]
        ].to_dict(orient="records"),
        "missing_values_after_validation": {
            key: int(value) for key, value in missing_before_drop.items()
        },
        "rows_removed_due_to_invalid_target": removed_invalid_target,
        "rows_after_cleaning": int(len(data)),
        "missing_cells_after_cleaning": int(data.isna().sum().sum()),
    }

    return data, duplicate_rows, report

def main():
    raw, source_path = load_data()
    cleaned, duplicate_rows, report = clean_data(raw)

    cleaned.to_csv(INTERIM / "cardekho_cleaned.csv", index=False)
    duplicate_rows.to_csv(OUTPUT / "duplicate_rows.csv", index=False)
    (OUTPUT / "cleaning_report.json").write_text(
        json.dumps(
            {"source_file": str(source_path), **report},
            indent=4,
            ensure_ascii=False,
            default=str
        ),
        encoding="utf-8"
    )

    print(json.dumps(report, indent=4, ensure_ascii=False, default=str))

if __name__ == "__main__":
    main()
