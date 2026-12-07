from pathlib import Path
import json
import time
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim" / "divar"
OUTPUT = ROOT / "outputs" / "divar" / "modeling"
OUTPUT.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42

CAT_COLUMNS = [
    "brand_en", "model", "city", "district", "body_color", "transmission",
    "body_status", "engine_condition_en", "chassis_condition_en",
    "fuel_type", "price_type",
]
NUM_COLUMNS = [
    "age_at_listing", "mileage_km", "km_per_year",
    "engine_liter", "insurance_months", "body_damage_level", "is_tehran",
    "listing_day_index", "listing_month", "listing_day_of_week",
]
FEATURE_COLUMNS = CAT_COLUMNS + NUM_COLUMNS

def metrics(y_true, prediction):
    y_true = np.asarray(y_true, dtype=float)
    prediction = np.maximum(np.asarray(prediction, dtype=float), 0)
    return {
        "mae_toman": float(mean_absolute_error(y_true, prediction)),
        "rmse_toman": float(np.sqrt(mean_squared_error(y_true, prediction))),
        "r2": float(r2_score(y_true, prediction)),
        "median_ape_pct": float(np.median(
            np.abs(y_true - prediction) / np.maximum(y_true, 1)
        ) * 100),
        "mape_pct": float(np.mean(
            np.abs(y_true - prediction) / np.maximum(y_true, 1)
        ) * 100),
    }

def make_models():
    models = {}
    try:
        from catboost import CatBoostRegressor
        models["CatBoost"] = CatBoostRegressor(
            iterations=600, depth=8, learning_rate=0.05,
            loss_function="RMSE", random_seed=RANDOM_STATE,
            verbose=False, allow_writing_files=False,
        )
    except ImportError:
        print("CatBoost is not installed; skipping it.")

    try:
        from lightgbm import LGBMRegressor
        models["LightGBM"] = LGBMRegressor(
            n_estimators=700, learning_rate=0.04, num_leaves=31,
            max_depth=-1, subsample=0.85, colsample_bytree=0.85,
            objective="regression", verbosity=-1, n_jobs=-1,
            random_state=RANDOM_STATE,
        )
    except ImportError:
        print("LightGBM is not installed; skipping it.")

    try:
        from xgboost import XGBRegressor
        models["XGBoost"] = XGBRegressor(
            n_estimators=700, max_depth=8, learning_rate=0.04,
            subsample=0.85, colsample_bytree=0.85,
            objective="reg:squarederror", tree_method="hist",
            enable_categorical=True, n_jobs=-1, random_state=RANDOM_STATE,
        )
    except ImportError:
        print("XGBoost is not installed; skipping it.")
    return models

def prepare_features(frame):
    data = frame.copy()
    date = pd.to_datetime(data["listing_date"], errors="coerce")
    data["listing_day_index"] = (date - pd.Timestamp("2024-01-01")).dt.days
    data["listing_month"] = date.dt.month
    data["listing_day_of_week"] = date.dt.dayofweek
    for column in CAT_COLUMNS:
        if column not in data:
            data[column] = "__MISSING__"
        data[column] = data[column].astype("string").fillna("__MISSING__").astype(str)
    for column in NUM_COLUMNS:
        if column not in data:
            data[column] = np.nan
        data[column] = pd.to_numeric(data[column], errors="coerce")
    return data[FEATURE_COLUMNS]

def align_categories(train, validation, test):
    frames = [train.copy(), validation.copy(), test.copy()]
    for column in CAT_COLUMNS:
        known = sorted(frames[0][column].astype(str).unique().tolist())
        categories = known + ["__UNKNOWN__"]
        for frame in frames:
            values = frame[column].astype(str)
            values = values.where(values.isin(known), "__UNKNOWN__")
            frame[column] = pd.Categorical(values, categories=categories)
    return frames

def temporal_partitions(data):
    normalized = data["listing_date"].dt.normalize()
    date_counts = normalized.value_counts().sort_index()
    if len(date_counts) < 5:
        raise ValueError(
            f"Only {len(date_counts)} distinct listing dates in the 2024 wave; "
            "at least five are required for temporal train/validation/test splits."
        )
    cumulative = date_counts.cumsum() / date_counts.sum()
    train_cut_index = int(np.searchsorted(cumulative.to_numpy(), 0.70, side="left"))
    validation_cut_index = int(np.searchsorted(cumulative.to_numpy(), 0.85, side="left"))
    train_cut_index = min(max(train_cut_index, 0), len(date_counts) - 3)
    validation_cut_index = min(
        max(validation_cut_index, train_cut_index + 1), len(date_counts) - 2
    )
    dates = date_counts.index
    train_dates = set(dates[:train_cut_index + 1])
    validation_dates = set(dates[train_cut_index + 1:validation_cut_index + 1])
    test_dates = set(dates[validation_cut_index + 1:])
    train = data.loc[normalized.isin(train_dates)].copy()
    validation = data.loc[normalized.isin(validation_dates)].copy()
    test = data.loc[normalized.isin(test_dates)].copy()
    return train, validation, test, {
        "train_last_date": str(pd.Timestamp(max(train_dates)).date()),
        "validation_first_date": str(pd.Timestamp(min(validation_dates)).date()),
        "validation_last_date": str(pd.Timestamp(max(validation_dates)).date()),
        "test_first_date": str(pd.Timestamp(min(test_dates)).date()),
        "test_last_date": str(pd.Timestamp(max(test_dates)).date()),
    }

def fit_model(name, model, X, y):
    if name == "CatBoost":
        cat_frame = X.copy()
        for column in CAT_COLUMNS:
            cat_frame[column] = cat_frame[column].astype(str)
        model.fit(cat_frame, np.log1p(y), cat_features=CAT_COLUMNS)
    elif name == "LightGBM":
        model.fit(X, np.log1p(y), categorical_feature=CAT_COLUMNS)
    else:
        model.fit(X, np.log1p(y))
    return model

def predict_price(name, model, X):
    prediction_frame = X
    if name == "CatBoost":
        prediction_frame = X.copy()
        for column in CAT_COLUMNS:
            prediction_frame[column] = prediction_frame[column].astype(str)
    return np.maximum(np.expm1(model.predict(prediction_frame)), 0)

def main():
    cleaned_path = INTERIM / "divar_cleaned.csv.gz"
    if not cleaned_path.exists():
        raise FileNotFoundError("Run src/data/clean_divar.py before Divar modeling.")

    data = pd.read_csv(cleaned_path, low_memory=False)
    data["listing_date"] = pd.to_datetime(data["listing_date"], errors="coerce")
    eligible = data.loc[
        data["is_modeling_eligible"].astype(bool)
        & data["price_toman"].notna()
        & data["listing_date"].notna()
    ].copy()

    # The 2022 and 2024 scrape waves have different price levels. The primary
    # forecasting experiment is therefore trained and evaluated within 2024.
    # The older wave is retained for drift diagnostics, not randomly mixed in.
    wave_summary = (
        eligible.groupby("scrape_wave", dropna=False)["price_toman"]
        .agg(listings="count", median_price_toman="median", mean_price_toman="mean")
        .reset_index()
    )
    wave_summary.to_csv(OUTPUT / "wave_price_drift.csv", index=False)
    current_wave = eligible.loc[eligible["listing_date"].dt.year.eq(2024)].copy()
    if current_wave.empty:
        raise ValueError("No eligible 2024 Divar listings were found.")

    current_wave = current_wave.sort_values("listing_date").reset_index(drop=True)
    train, validation, test, split_info = temporal_partitions(current_wave)
    X_train = prepare_features(train)
    X_validation = prepare_features(validation)
    X_test = prepare_features(test)
    X_train, X_validation, X_test = align_categories(
        X_train, X_validation, X_test
    )
    y_train = train["price_toman"].astype(float)
    y_validation = validation["price_toman"].astype(float)
    y_test = test["price_toman"].astype(float)

    validation_rows = [{
        "model": "Median baseline",
        **metrics(y_validation, np.repeat(y_train.median(), len(y_validation))),
    }]
    fitted_models = {}
    for name, estimator in make_models().items():
        print(f"Training {name} on {len(train):,} listings...")
        started = time.perf_counter()
        fitted = fit_model(name, estimator, X_train, y_train)
        elapsed = time.perf_counter() - started
        prediction = predict_price(name, fitted, X_validation)
        validation_rows.append({
            "model": name,
            "fit_seconds": round(elapsed, 2),
            **metrics(y_validation, prediction),
        })
        fitted_models[name] = estimator

    validation_metrics = pd.DataFrame(validation_rows).sort_values(
        "mae_toman"
    ).reset_index(drop=True)
    validation_metrics.to_csv(OUTPUT / "validation_metrics.csv", index=False)
    best_name = validation_metrics.iloc[0]["model"]

    if best_name == "Median baseline":
        test_prediction = np.repeat(y_train.median(), len(y_test))
    else:
        # Refit the selected family on train + validation, then evaluate once
        # on the chronologically later untouched test window.
        combined_X = pd.concat([X_train, X_validation], ignore_index=True)
        combined_y = pd.concat([y_train, y_validation], ignore_index=True)
        combined_test = X_test.copy()
        best_estimator = make_models()[best_name]
        best_estimator = fit_model(
            best_name, best_estimator, combined_X, combined_y
        )
        test_prediction = predict_price(best_name, best_estimator, combined_test)

    test_metrics = pd.DataFrame([{
        "selected_model": best_name,
        **metrics(y_test, test_prediction),
    }])
    test_metrics.to_csv(OUTPUT / "test_metrics.csv", index=False)
    predictions = test[["listing_date", "price_toman"]].copy()
    predictions["prediction_toman"] = test_prediction
    predictions["absolute_error_toman"] = (
        predictions["price_toman"] - predictions["prediction_toman"]
    ).abs()
    predictions.to_csv(OUTPUT / "test_predictions.csv", index=False)

    price_bins = pd.qcut(
        predictions["price_toman"], q=5, duplicates="drop"
    )
    predictions["actual_price_quantile"] = price_bins.astype(str)
    price_error_rows = []
    for price_bin, group in predictions.groupby("actual_price_quantile", observed=True):
        price_error_rows.append({
            "actual_price_quantile": price_bin,
            "n": int(len(group)),
            "min_price_toman": float(group["price_toman"].min()),
            "max_price_toman": float(group["price_toman"].max()),
            "mae_toman": float(group["absolute_error_toman"].mean()),
            "median_ape_pct": float((
                group["absolute_error_toman"]
                / group["price_toman"].clip(lower=1)
            ).median() * 100),
        })
    error_by_price = pd.DataFrame(price_error_rows)
    error_by_price.to_csv(OUTPUT / "error_by_price_quantile.csv", index=False)

    report = {
        "dataset_rows_eligible_all_waves": int(len(eligible)),
        "dataset_rows_2024_wave": int(len(current_wave)),
        "rows_2022_wave_not_mixed_into_primary_training": int(
            eligible["listing_date"].dt.year.eq(2022).sum()
        ),
        "rows_train": int(len(train)),
        "rows_validation": int(len(validation)),
        "rows_test": int(len(test)),
        "temporal_split": split_info,
        "selected_model_by_validation_mae": best_name,
        "target_transform": "log1p(price_toman), inverse transform expm1",
        "feature_columns": FEATURE_COLUMNS,
        "reason_for_temporal_protocol": (
            "The 2022 and 2024 scrape waves exhibit price-level drift. "
            "The primary experiment uses an ordered split within the 2024 wave; "
            "2022 is reported separately for drift analysis."
        ),
    }
    (OUTPUT / "training_report.json").write_text(
        json.dumps(report, indent=4, ensure_ascii=False, default=str),
        encoding="utf-8",
    )
    print(validation_metrics.to_string(index=False))
    print(test_metrics.to_string(index=False))
    print(error_by_price.to_string(index=False))
    print(json.dumps(report, indent=4, ensure_ascii=False))

if __name__ == "__main__":
    main()
