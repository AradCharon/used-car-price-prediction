from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"

CANDIDATE_PATHS = [
    RAW_DIR / "cardekho" / "cardekho.csv",
    ROOT / "data" / "cardekho_dataset.csv",
    ROOT / "cardekho_dataset.csv",
]

SOURCE_PATHS = {
    "cardekho": CANDIDATE_PATHS,
    "bama": [RAW_DIR / "bama" / "bama_ml_dataset.csv"],
    "divar": [RAW_DIR / "divar" / "final2024.csv"],
}

SUPPORTED_SUFFIXES = [".csv", ".tsv", ".xlsx", ".xls", ".json", ".parquet"]

EXPECTED_COLUMNS = [
    "car_name", "brand", "model", "vehicle_age", "km_driven",
    "seller_type", "fuel_type", "transmission_type", "mileage",
    "engine", "max_power", "seats", "selling_price"
]

BAMA_EXPECTED_COLUMNS = [
    "brand", "model", "year", "mileage_km", "city", "price",
    "price_type", "transmission", "body_color", "inside_color",
    "body_status", "engine_liter", "link"
]

DIVAR_EXPECTED_COLUMNS = [
    "city", "model_year", "color", "mileage", "brand", "body_condition",
    "price", "engine_condition", "chassis_condition", "third_party_insurance",
    "gearbox", "selling_method", "time", "location", "id", "title",
    "fuel_type", "front_chassis", "rear_chassis"
]

def find_data_file(path=None):
    if path is not None:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = ROOT / candidate
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"Dataset not found: {candidate}")

    for candidate in CANDIDATE_PATHS:
        if candidate.exists():
            return candidate

    raise FileNotFoundError(
        "Place the raw file at data/raw/cardekho/cardekho.csv "
        "or data/cardekho_dataset.csv."
    )

def find_source_file(name, path=None):
    if name == "cardekho":
        return find_data_file(path)

    if path is not None:
        candidate = Path(path)
        if not candidate.is_absolute():
            candidate = ROOT / candidate
        if candidate.exists():
            return candidate
        raise FileNotFoundError(f"Dataset not found: {candidate}")

    for candidate in SOURCE_PATHS.get(name, []):
        if candidate.exists():
            return candidate

    discovered = discover_files(name)
    if discovered:
        return discovered[0]

    raise FileNotFoundError(
        f"No raw file found for '{name}'. Place it inside data/raw/{name}/."
    )

def discover_files(name):
    folder = RAW_DIR / name
    if not folder.exists():
        return []
    return sorted(
        file for file in folder.iterdir()
        if file.is_file() and file.suffix.lower() in SUPPORTED_SUFFIXES
    )

def read_table(file_path):
    suffix = Path(file_path).suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(file_path, encoding="utf-8-sig")
    if suffix == ".tsv":
        return pd.read_csv(file_path, sep="\t", encoding="utf-8-sig")
    if suffix in (".xlsx", ".xls"):
        return pd.read_excel(file_path)
    if suffix == ".json":
        return pd.read_json(file_path)
    if suffix == ".parquet":
        return pd.read_parquet(file_path)
    raise ValueError(f"Unsupported file type: {suffix}")

def handle_unnamed_columns(df):
    unnamed = [
        column for column in df.columns
        if column.startswith("unnamed:")
    ]
    for column in unnamed:
        values = pd.to_numeric(df[column], errors="coerce")
        expected = pd.Series(range(len(df)), index=df.index)
        if values.reset_index(drop=True).equals(expected.reset_index(drop=True)):
            df = df.drop(columns=column)
        elif column == "unnamed: 0":
            df = df.rename(columns={column: "source_row_id"})
        else:
            df = df.drop(columns=column)
    return df

def load_data(path=None):
    file_path = find_data_file(path)
    df = pd.read_csv(file_path)
    df.columns = [str(column).strip().lower() for column in df.columns]
    df = handle_unnamed_columns(df)
    return df, file_path

def load_bama(path=None):
    file_path = find_source_file("bama", path)
    df = read_table(file_path)
    df.columns = [str(column).strip().lower() for column in df.columns]
    df = handle_unnamed_columns(df)
    return df, file_path

def load_divar(path=None):
    file_path = find_source_file("divar", path)
    df = pd.read_csv(file_path, encoding="utf-8-sig", dtype=str, low_memory=False)
    df.columns = [str(column).strip().lower() for column in df.columns]
    df = handle_unnamed_columns(df)
    return df, file_path

def load_dataset(name, path=None):
    if name == "cardekho":
        return load_data(path)
    if name == "bama":
        return load_bama(path)
    if name == "divar":
        return load_divar(path)
    file_path = find_source_file(name, path)
    df = read_table(file_path)
    df.columns = [str(column).strip().lower() for column in df.columns]
    df = handle_unnamed_columns(df)
    return df, file_path

def validate_schema(df, expected=None):
    expected = EXPECTED_COLUMNS if expected is None else expected
    missing_columns = sorted(set(expected) - set(df.columns))
    extra_columns = sorted(set(df.columns) - set(expected))
    if missing_columns:
        raise ValueError(f"Missing expected columns: {missing_columns}")
    return {
        "missing_expected_columns": missing_columns,
        "extra_columns": extra_columns,
        "column_order": list(df.columns),
    }
