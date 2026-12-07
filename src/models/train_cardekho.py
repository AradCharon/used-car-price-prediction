from pathlib import Path
import json
import sys
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "preprocessing"))
from preprocessing import build_preprocessor, make_xy

PROCESSED = ROOT / "data" / "processed" / "cardekho"
OUTPUT = ROOT / "outputs" / "cardekho" / "modeling"
OUTPUT.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42

def make_models():
    models = {
        "Linear Regression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "Lasso": Lasso(alpha=0.001, max_iter=50000),
        "Decision Tree": DecisionTreeRegressor(
            max_depth=14, min_samples_leaf=5, random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=300, min_samples_leaf=2, max_features=1.0,
            n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=2, max_features=1.0,
            n_jobs=-1, random_state=RANDOM_STATE
        ),
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=250, learning_rate=0.05, max_depth=2,
            min_samples_leaf=5, loss="huber", random_state=RANDOM_STATE
        ),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.06, max_leaf_nodes=31,
            l2_regularization=1.0, random_state=RANDOM_STATE
        ),
    }
    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(
            n_estimators=500, max_depth=7, learning_rate=0.04,
            subsample=0.85, colsample_bytree=0.85,
            objective="reg:squarederror", tree_method="hist",
            n_jobs=-1, random_state=RANDOM_STATE
        )
    except ImportError:
        print("XGBoost unavailable; skipping it.")
    try:
        from lightgbm import LGBMRegressor
        models["LightGBM"] = LGBMRegressor(
            n_estimators=500, learning_rate=0.04, num_leaves=31,
            subsample=0.85, colsample_bytree=0.85,
            verbosity=-1, n_jobs=-1, random_state=RANDOM_STATE
        )
    except ImportError:
        print("LightGBM unavailable; skipping it.")
    return models

def score(y_true, prediction):
    prediction = np.maximum(np.asarray(prediction, dtype=float), 0)
    y_true = np.asarray(y_true, dtype=float)
    return {
        "mae": float(mean_absolute_error(y_true, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "r2": float(r2_score(y_true, prediction)),
        "rmsle": float(np.sqrt(np.mean(
            (np.log1p(y_true) - np.log1p(prediction)) ** 2
        ))),
        "mape_pct": float(np.mean(
            np.abs(y_true - prediction) / np.maximum(y_true, 1)
        ) * 100),
        "median_ape_pct": float(np.median(
            np.abs(y_true - prediction) / np.maximum(y_true, 1)
        ) * 100),
    }

def main():
    train_path = PROCESSED / "train.csv"
    test_path = PROCESSED / "test.csv"
    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Run src/preprocessing/prepare_cardekho.py before training."
        )

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    X_train, y_train = make_xy(train)
    X_test, y_test = make_xy(test)

    rows, prediction_columns = [], {"y_true": y_test.to_numpy()}
    best_name, best_mae, best_model = None, float("inf"), None

    for name, estimator in make_models().items():
        print(f"Fitting {name}...")
        pipeline = Pipeline([
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ])
        model = TransformedTargetRegressor(
            regressor=pipeline,
            func=np.log1p,
            inverse_func=np.expm1,
            check_inverse=False,
        )
        started = time.perf_counter()
        model.fit(X_train, y_train)
        fit_seconds = time.perf_counter() - started
        prediction = np.maximum(model.predict(X_test), 0)
        metrics = score(y_test, prediction)
        rows.append({
            "model": name,
            "fit_seconds": round(fit_seconds, 2),
            **metrics,
        })
        prediction_columns[name] = prediction
        if metrics["mae"] < best_mae:
            best_name, best_mae, best_model = name, metrics["mae"], model

    metrics = pd.DataFrame(rows).sort_values("mae").reset_index(drop=True)
    metrics.to_csv(OUTPUT / "metrics.csv", index=False)
    pd.DataFrame(prediction_columns).to_csv(
        OUTPUT / "test_predictions.csv", index=False
    )
    if best_model is not None:
        joblib.dump(best_model, OUTPUT / "best_model.joblib")
    summary = {
        "best_model_by_test_mae": best_name,
        "best_test_mae": best_mae,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "target_transform": "log1p; predictions inverse-transformed with expm1",
        "selection_note": (
            "The supplied test set is used for reporting and model ranking. "
            "For a final unbiased estimate, use a separate validation set for model selection."
        ),
    }
    (OUTPUT / "training_report.json").write_text(
        json.dumps(summary, indent=4), encoding="utf-8"
    )
    print(metrics.to_string(index=False))
    print(json.dumps(summary, indent=4))

if __name__ == "__main__":
    main()
