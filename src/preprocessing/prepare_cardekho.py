from pathlib import Path
import json
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[2]
for module_dir in [ROOT / "src" / "features", ROOT / "src" / "preprocessing"]:
    if str(module_dir) not in sys.path:
        sys.path.insert(0, str(module_dir))

from feature_engineering import engineer_features
from preprocessing import (
    FEATURE_DICTIONARY, FEATURE_COLUMNS, NUMERIC_FEATURES, CATEGORICAL_FEATURES,
    TARGET, TEST_SIZE, RANDOM_STATE, MIN_CATEGORY_COUNT,
    build_preprocessor, split_data, make_xy,
)

INTERIM = ROOT / "data" / "interim" / "cardekho"
PROCESSED = ROOT / "data" / "processed" / "cardekho"
OUTPUT = ROOT / "outputs" / "cardekho"
PROCESSED.mkdir(parents=True, exist_ok=True)
OUTPUT.mkdir(parents=True, exist_ok=True)

def build_split_report(train, test, pre_split):
    ks_rows = []
    for column in NUMERIC_FEATURES + [TARGET]:
        statistic, p_value = ks_2samp(
            train[column].dropna(), test[column].dropna()
        )
        ks_rows.append({
            "feature": column,
            "ks_statistic": round(float(statistic), 4),
            "p_value": round(float(p_value), 4),
        })
    return {
        "rows_total": int(len(pre_split)),
        "rows_train": int(len(train)),
        "rows_test": int(len(test)),
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "stratified_by": f"{TARGET} deciles",
        "train_test_row_overlap": int(
            len(set(train["source_row_id"]) & set(test["source_row_id"]))
        ),
        "target_median_train": float(train[TARGET].median()),
        "target_median_test": float(test[TARGET].median()),
        "ks_tests": ks_rows,
    }

def main():
    cleaned = pd.read_csv(INTERIM / "cardekho_cleaned.csv")
    pre_split = engineer_features(cleaned)
    pre_split.to_csv(PROCESSED / "cardekho_pre_split.csv", index=False)

    train, test = split_data(pre_split)
    train.to_csv(PROCESSED / "train.csv", index=False)
    test.to_csv(PROCESSED / "test.csv", index=False)

    X_train, y_train = make_xy(train)
    X_test, y_test = make_xy(test)

    preprocessor = build_preprocessor()
    X_train_processed = preprocessor.fit_transform(X_train)
    X_test_processed = preprocessor.transform(X_test)
    feature_names = preprocessor.get_feature_names_out().tolist()

    np.savez_compressed(
        PROCESSED / "processed_arrays.npz",
        X_train=X_train_processed,
        X_test=X_test_processed,
        y_train=y_train.to_numpy(),
        y_test=y_test.to_numpy(),
        feature_names=np.array(feature_names),
    )
    joblib.dump(preprocessor, PROCESSED / "preprocessor.joblib")

    numeric_imputer = preprocessor.named_transformers_["num"].named_steps["imputer"]
    categorical_imputer = preprocessor.named_transformers_["cat"].named_steps["imputer"]
    preprocessing_report = {
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "min_category_count": MIN_CATEGORY_COUNT,
        "fitted_on": "train only",
        "numeric_imputer_medians": dict(zip(
            NUMERIC_FEATURES, [float(v) for v in numeric_imputer.statistics_]
        )),
        "categorical_imputer_modes": dict(zip(
            CATEGORICAL_FEATURES, [str(v) for v in categorical_imputer.statistics_]
        )),
        "missing_cells_train_before": int(X_train.isna().sum().sum()),
        "missing_cells_test_before": int(X_test.isna().sum().sum()),
        "nan_cells_train_after": int(np.isnan(X_train_processed).sum()),
        "nan_cells_test_after": int(np.isnan(X_test_processed).sum()),
        "n_features_after_encoding": len(feature_names),
        "x_train_shape": list(X_train_processed.shape),
        "x_test_shape": list(X_test_processed.shape),
    }

    (OUTPUT / "split_report.json").write_text(
        json.dumps(build_split_report(train, test, pre_split), indent=4, ensure_ascii=False),
        encoding="utf-8"
    )
    (OUTPUT / "preprocessing_report.json").write_text(
        json.dumps(preprocessing_report, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )
    (OUTPUT / "feature_names.json").write_text(
        json.dumps(feature_names, indent=4, ensure_ascii=False),
        encoding="utf-8"
    )
    pd.DataFrame(
        FEATURE_DICTIONARY, columns=["column", "role", "decision", "rationale"]
    ).to_csv(OUTPUT / "feature_dictionary.csv", index=False)

    print(json.dumps(preprocessing_report, indent=4, ensure_ascii=False))
    print(f"train={train.shape} test={test.shape}")

if __name__ == "__main__":
    main()
