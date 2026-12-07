from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"

def has_raw_files(name):
    folder = RAW / name
    return folder.exists() and any(
        path.is_file() and path.suffix.lower() in {".csv", ".tsv", ".xlsx", ".xls", ".json", ".parquet"}
        for path in folder.iterdir()
    )

def run(script, *args, optional=False):
    if not script.exists():
        message = f"SKIPPED: script not found: {script.relative_to(ROOT)}"
        if optional:
            print(message)
            return "SKIPPED"
        raise FileNotFoundError(message)
    print(f"\nRunning: {script.relative_to(ROOT)}")
    try:
        subprocess.run([sys.executable, str(script), *args], cwd=ROOT, check=True)
        return "SUCCESS"
    except subprocess.CalledProcessError:
        print(f"\nFAILED: {script.relative_to(ROOT)}")
        raise

def main():
    status = {}
    status["inspection"] = run(ROOT / "src" / "data" / "inspect_data.py")

    for name in ("cardekho", "bama", "divar", "cars_db"):
        if not has_raw_files(name):
            status[f"clean_{name}"] = "SKIPPED (raw dataset missing)"
            print(f"\nSkipping {name}: no raw file in data/raw/{name}/.")
            continue

        if name == "cars_db":
            script = ROOT / "src" / "data" / "clean_cars_db.py"
            if not script.exists() or script.stat().st_size == 0:
                status["clean_cars_db"] = "SKIPPED (cleaning script not implemented)"
                print("\nSkipping cars_db: clean_cars_db.py is still empty.")
                continue
        else:
            script = ROOT / "src" / "data" / f"clean_{name}.py"

        if name == "divar":
            brand_map = ROOT / "data" / "interim" / "bama" / "bama_brand_map.csv"
            if not brand_map.exists():
                status["clean_divar"] = "SKIPPED (Bama brand map unavailable)"
                print("\nSkipping Divar: run Bama cleaning first to build the shared brand map.")
                continue

        status[f"clean_{name}"] = run(script)

    cardekho_cleaned = ROOT / "data" / "interim" / "cardekho" / "cardekho_cleaned.csv"
    if cardekho_cleaned.exists() and status.get("clean_cardekho") == "SUCCESS":
        status["prepare_cardekho"] = run(
            ROOT / "src" / "preprocessing" / "prepare_cardekho.py"
        )
        status["train_cardekho"] = run(
            ROOT / "src" / "models" / "train_cardekho.py", optional=True
        )
    else:
        status["prepare_cardekho"] = "SKIPPED (cleaned data unavailable)"

    divar_cleaned = ROOT / "data" / "interim" / "divar" / "divar_cleaned.csv.gz"
    if divar_cleaned.exists() and status.get("clean_divar") == "SUCCESS":
        status["train_divar"] = run(
            ROOT / "src" / "models" / "train_divar.py", optional=True
        )
    else:
        status["train_divar"] = "SKIPPED (cleaned data unavailable)"

    print("\n" + "=" * 58)
    print("PIPELINE SUMMARY")
    print("=" * 58)
    for step, result in status.items():
        print(f"{step:<24} {result}")
    print("=" * 58)

if __name__ == "__main__":
    main()
