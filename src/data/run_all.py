from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = [
    [ROOT / "src" / "data" / "inspect_data.py"],
    [ROOT / "src" / "data" / "clean_cardekho.py"],
    [ROOT / "src" / "data" / "clean_bama.py"],
    [ROOT / "src" / "data" / "clean_divar.py"],
    [ROOT / "src" / "preprocessing" / "prepare_cardekho.py"],
    [ROOT / "src" / "models" / "train_cardekho.py"],
]

def main():
    for script, *arguments in SCRIPTS:
        print(f"\nRunning: {script.relative_to(ROOT)}")
        subprocess.run([sys.executable, str(script), *arguments], check=True)

if __name__ == "__main__":
    main()
