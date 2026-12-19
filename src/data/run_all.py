from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]

def run(script: str, *args: str) -> None:
    path = ROOT / script
    print(f"\n>>> {script} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, str(path), *args], cwd=ROOT, check=True)

def main() -> None:
    run("src/data/inspect_data.py", "cardekho", "bama")
    run("src/data/clean_cardekho.py")
    run("src/data/clean_bama.py")
    divar_raw = ROOT / "data/raw/divar/final2024.csv"
    if divar_raw.exists():
        run("src/data/clean_divar.py")
    else:
        print("\n[SKIP] Divar raw file not found. The supplied standardized Divar table can still be used by the research notebook.")
    run("src/preprocessing/prepare_cardekho.py")
    run("src/models/train_cardekho.py")

if __name__ == "__main__":
    main()
