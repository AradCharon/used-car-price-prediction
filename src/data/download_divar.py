from pathlib import Path
import shutil
import sys

import kagglehub

ROOT = Path(__file__).resolve().parents[2]
TARGET_DIR = ROOT / "data" / "raw" / "divar"
DATASET = "arianghasemi/divar-cars"
MIN_ROWS = 1000
SUPPORTED_SUFFIXES = [".csv", ".tsv", ".xlsx", ".xls", ".json", ".parquet"]

def count_rows(file_path):
    suffix = file_path.suffix.lower()
    if suffix in (".csv", ".tsv"):
        with open(file_path, "rb") as handle:
            return max(sum(1 for _ in handle) - 1, 0)
    import pandas as pd
    if suffix in (".xlsx", ".xls"):
        return len(pd.read_excel(file_path))
    if suffix == ".json":
        return len(pd.read_json(file_path))
    if suffix == ".parquet":
        return len(pd.read_parquet(file_path))
    return 0

def main(min_rows=MIN_ROWS):
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    downloaded = Path(kagglehub.dataset_download(DATASET))
    print("Downloaded to:", downloaded)

    files = sorted(
        path for path in downloaded.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )
    if not files:
        print("No supported data files were found in the dataset.")
        return

    for path in files:
        rows = count_rows(path)
        if rows < min_rows:
            print(f"SKIPPED  {path.name}: {rows} rows (< {min_rows}, treated as the small sample file)")
            continue
        destination = TARGET_DIR / path.name
        shutil.copy2(path, destination)
        print(f"COPIED   {path.name}: {rows} rows -> {destination.relative_to(ROOT)}")

if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else MIN_ROWS)
