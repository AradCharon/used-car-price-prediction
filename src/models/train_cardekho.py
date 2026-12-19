from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
for module_dir in [ROOT / "src" / "preprocessing", ROOT / "src" / "models"]:
    if str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))

from preprocessing import load_split, make_xy
from models import get_models, STAGES
from evaluate import evaluate_model

OUTPUT = ROOT / "outputs" / "cardekho" / "modeling"

def slugify(name):
    return "".join(character.lower() if character.isalnum() else "_" for character in name).strip("_")

def stage_dir(stage):
    path = OUTPUT / stage
    path.mkdir(parents=True, exist_ok=True)
    return path

def stage_is_cached(stage):
    folder = OUTPUT / stage
    required = ["metrics.csv", "cv_folds.csv", "test_predictions.csv"]
    return all((folder / name).exists() for name in required)

def tree_impurity_importance(name, fitted, feature_names):
    estimator = fitted
    if hasattr(estimator, "best_estimator_"):
        estimator = estimator.best_estimator_
    pipeline = estimator.regressor_
    model = pipeline.named_steps["model"]
    if not hasattr(model, "feature_importances_"):
        return None
    names = pipeline.named_steps["preprocessor"].get_feature_names_out()
    return pd.DataFrame({
        "model": name,
        "feature": names,
        "importance": model.feature_importances_,
    })

def run_stage(stage, use_cache=False, verbose=True):
    if use_cache and stage_is_cached(stage):
        return load_stage_results(stage)

    train, test = load_split()
    X_train, y_train = make_xy(train)
    X_test, y_test = make_xy(test)

    rows, folds, importances, impurity = [], [], [], []
    predictions = pd.DataFrame({
        "source_row_id": test["source_row_id"],
        "y_true": y_test.to_numpy(),
    })
    train_predictions = pd.DataFrame({
        "source_row_id": train["source_row_id"],
        "y_true": y_train.to_numpy(),
    })
    best_params = {}
    folder = stage_dir(stage)

    for name, spec in get_models(stage).items():
        if verbose:
            print(f"[{stage}] training {name}", flush=True)
        result = evaluate_model(name, spec, X_train, y_train, X_test, y_test)
        rows.append(result["row"])
        folds.append(result["folds"])
        predictions[name] = result["test_pred"]
        train_predictions[name] = result["train_pred"]
        if result["importance"] is not None:
            importances.append(result["importance"])
        if result["best_params"]:
            best_params[name] = result["best_params"]
        if result["search_results"] is not None:
            result["search_results"].to_csv(folder / f"tuning_{slugify(name)}.csv", index=False)
        tree_scores = tree_impurity_importance(name, result["fitted"], X_train.columns)
        if tree_scores is not None:
            impurity.append(tree_scores)
        if verbose:
            row = result["row"]
            print(
                f"    test MAE={row['test_mae']:.0f} RMSE={row['test_rmse']:.0f} "
                f"R2={row['test_r2']:.4f} RMSLE={row['test_rmsle']:.4f} "
                f"fit={row['fit_seconds']:.1f}s",
                flush=True,
            )

    metrics = pd.DataFrame(rows)
    metrics.insert(0, "stage", stage)
    metrics.to_csv(folder / "metrics.csv", index=False)
    pd.concat(folds, ignore_index=True).to_csv(folder / "cv_folds.csv", index=False)
    predictions.to_csv(folder / "test_predictions.csv", index=False)
    train_predictions.to_csv(folder / "train_predictions.csv", index=False)
    if importances:
        pd.concat(importances, ignore_index=True).to_csv(folder / "permutation_importance.csv", index=False)
    if impurity:
        pd.concat(impurity, ignore_index=True).to_csv(folder / "impurity_importance.csv", index=False)
    (folder / "best_params.json").write_text(
        json.dumps(best_params, indent=4, ensure_ascii=False, default=str), encoding="utf-8"
    )
    return load_stage_results(stage)

def load_stage_results(stage):
    folder = OUTPUT / stage
    results = {
        "metrics": pd.read_csv(folder / "metrics.csv"),
        "cv_folds": pd.read_csv(folder / "cv_folds.csv"),
        "test_predictions": pd.read_csv(folder / "test_predictions.csv"),
        "train_predictions": pd.read_csv(folder / "train_predictions.csv"),
        "best_params": json.loads((folder / "best_params.json").read_text(encoding="utf-8")),
        "tuning": {},
    }
    for optional in ["permutation_importance", "impurity_importance"]:
        path = folder / f"{optional}.csv"
        results[optional] = pd.read_csv(path) if path.exists() else None
    for path in folder.glob("tuning_*.csv"):
        results["tuning"][path.stem.replace("tuning_", "")] = pd.read_csv(path)
    return results

def combine_stages(stages=tuple(STAGES)):
    frames = [
        pd.read_csv(OUTPUT / stage / "metrics.csv")
        for stage in stages if (OUTPUT / stage / "metrics.csv").exists()
    ]
    combined = pd.concat(frames, ignore_index=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    combined.to_csv(OUTPUT / "all_models_metrics.csv", index=False)
    return combined

def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    requested = argv if argv else list(STAGES)
    for stage in requested:
        run_stage(stage, use_cache=not argv)
    combined = combine_stages()
    columns = ["model", "test_mae", "test_rmse", "test_r2", "test_rmsle", "cv_rmsle_mean"]
    print(combined[columns].round(4).to_string(index=False))

if __name__ == "__main__":
    main()
