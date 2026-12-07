import time

import numpy as np
import pandas as pd

from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_log_error,
)
from sklearn.model_selection import KFold, cross_validate

CV_SPLITS = 5
RANDOM_STATE = 42
CV_SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
    "rmsle": "neg_root_mean_squared_log_error",
}
METRIC_NAMES = ["mae", "rmse", "r2", "rmsle", "mape", "median_ape"]

def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ape = np.abs(y_true - y_pred) / y_true
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
        "rmsle": float(root_mean_squared_log_error(y_true, np.clip(y_pred, 0, None))),
        "mape": float(np.mean(ape) * 100),
        "median_ape": float(np.median(ape) * 100),
    }

def cross_validate_model(estimator, X, y, n_splits=CV_SPLITS):
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_validate(
        estimator, X, y, cv=cv, scoring=CV_SCORING, n_jobs=1, return_train_score=False
    )
    folds = pd.DataFrame({
        "fold": np.arange(1, n_splits + 1),
        "mae": -scores["test_mae"],
        "rmse": -scores["test_rmse"],
        "r2": scores["test_r2"],
        "rmsle": -scores["test_rmsle"],
        "fit_seconds": scores["fit_time"],
    })
    return folds

def extract_search_details(estimator):
    if not hasattr(estimator, "best_params_"):
        return {}, None
    params = {
        key.replace("regressor__model__", ""): value
        for key, value in estimator.best_params_.items()
    }
    results = pd.DataFrame(estimator.cv_results_)
    results = results.rename(columns=lambda column: column.replace("param_regressor__model__", ""))
    keep = [
        column for column in results.columns
        if not column.startswith(("split", "param_regressor", "std_fit", "std_score", "mean_score_time", "std_score_time"))
        and column != "params"
    ]
    results = results[keep].copy()
    results["rmsle_cv"] = -results["mean_test_score"]
    return params, results.drop(columns=["mean_test_score"], errors="ignore")

def evaluate_model(name, spec, X_train, y_train, X_test, y_test, with_importance=True):
    estimator = spec["estimator"]

    folds = cross_validate_model(estimator, X_train, y_train)

    start = time.perf_counter()
    estimator.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - start

    train_pred = estimator.predict(X_train)
    test_pred = estimator.predict(X_test)
    train_metrics = regression_metrics(y_train, train_pred)
    test_metrics = regression_metrics(y_test, test_pred)

    best_params, search_results = extract_search_details(estimator)

    row = {"model": name, "family": spec["family"]}
    for metric in METRIC_NAMES:
        row[f"train_{metric}"] = train_metrics[metric]
    for metric in METRIC_NAMES:
        row[f"test_{metric}"] = test_metrics[metric]
    for metric in ["mae", "rmse", "r2", "rmsle"]:
        row[f"cv_{metric}_mean"] = float(folds[metric].mean())
        row[f"cv_{metric}_std"] = float(folds[metric].std(ddof=1))
    row["fit_seconds"] = float(fit_seconds)
    row["best_params"] = str(best_params) if best_params else ""

    importance = None
    if with_importance and spec["family"] != "baseline":
        result = permutation_importance(
            estimator, X_test, y_test,
            scoring="neg_root_mean_squared_log_error",
            n_repeats=5, random_state=RANDOM_STATE, n_jobs=1,
        )
        importance = pd.DataFrame({
            "model": name,
            "feature": X_test.columns,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        })

    folds.insert(0, "model", name)

    return {
        "row": row,
        "folds": folds,
        "test_pred": test_pred,
        "train_pred": train_pred,
        "search_results": search_results,
        "best_params": best_params,
        "importance": importance,
        "fitted": estimator,
    }

SEGMENT_LABELS = ["Q1 cheapest", "Q2", "Q3", "Q4", "Q5 priciest"]

def error_by_segment(predictions, model_names, q=5):
    frame = predictions.copy()
    frame["segment"] = pd.qcut(frame["y_true"], q=q, labels=SEGMENT_LABELS[:q] if q <= 5 else None)
    rows = []
    for name in model_names:
        absolute = (frame[name] - frame["y_true"]).abs()
        relative = absolute / frame["y_true"] * 100
        grouped = pd.DataFrame({"mae": absolute, "median_ape": relative, "segment": frame["segment"]}).groupby("segment", observed=True)
        summary = grouped.agg(mae=("mae", "mean"), median_ape=("median_ape", "median")).reset_index()
        summary.insert(0, "model", name)
        rows.append(summary)
    return pd.concat(rows, ignore_index=True)

def bootstrap_metric(y_true, y_pred, metric="mae", n_resamples=1000, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    size = len(y_true)
    values = np.empty(n_resamples)
    for index in range(n_resamples):
        sample = rng.integers(0, size, size)
        values[index] = regression_metrics(y_true[sample], y_pred[sample])[metric]
    return values
