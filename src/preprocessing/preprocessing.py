from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
INTERIM = ROOT / "data" / "interim" / "cardekho"
PROCESSED = ROOT / "data" / "processed" / "cardekho"
OUTPUT = ROOT / "outputs" / "cardekho"

TARGET = "selling_price"
TEST_SIZE = 0.2
RANDOM_STATE = 42
MIN_CATEGORY_COUNT = 10
STRATIFICATION_BINS = 10

NUMERIC_FEATURES = [
    "vehicle_age",
    "km_driven",
    "km_driven_log",
    "km_per_year",
    "mileage",
    "engine",
    "max_power",
    "power_per_engine",
    "seats",
]

CATEGORICAL_FEATURES = [
    "brand",
    "car_name",
    "seller_type",
    "fuel_type",
    "transmission_type",
    "brand_tier",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_DICTIONARY = [
    ("source_row_id", "identifier", "excluded", "Row id inherited from the original export; kept only for provenance and leakage checks."),
    ("car_name", "categorical", "kept", "Brand plus model; unique key that avoids model-name collisions across brands."),
    ("brand", "categorical", "kept", "Manufacturer; strong price signal."),
    ("model", "categorical", "dropped", "Fully contained in car_name; keeping both would duplicate information."),
    ("vehicle_age", "numeric", "kept", "Age in years; strongest depreciation driver."),
    ("km_driven", "numeric", "kept", "Odometer reading; 13 implausible values were set to missing during cleaning and are imputed on train only."),
    ("km_driven_log", "numeric", "engineered", "log1p of km_driven; reduces right skew for linear models."),
    ("km_per_year", "numeric", "engineered", "Usage intensity: km_driven divided by max(vehicle_age, 1)."),
    ("mileage", "numeric", "kept", "Fuel efficiency (km per litre or equivalent)."),
    ("engine", "numeric", "kept", "Engine displacement in cc."),
    ("max_power", "numeric", "kept", "Maximum power in bhp."),
    ("power_per_engine", "numeric", "engineered", "bhp per 1000 cc; separates tuned or turbo engines from basic ones."),
    ("seats", "numeric", "kept", "Seating capacity; 2 invalid zeros were set to missing and are imputed on train only."),
    ("seller_type", "categorical", "kept", "Dealer, Individual or Trustmark Dealer."),
    ("fuel_type", "categorical", "kept", "Petrol, Diesel, CNG, LPG or Electric."),
    ("transmission_type", "categorical", "kept", "Manual or Automatic."),
    ("brand_tier", "categorical", "engineered", "Rule-based market segment (luxury, premium, economy); no statistic is learned from data."),
    (TARGET, "target", "target", "Selling price in Indian rupees; modeled on the log1p scale and evaluated on the original scale."),
]

def build_preprocessor(
    numeric_features=NUMERIC_FEATURES,
    categorical_features=CATEGORICAL_FEATURES,
    min_category_count=MIN_CATEGORY_COUNT,
):
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(
            handle_unknown="infrequent_if_exist",
            min_frequency=min_category_count,
            sparse_output=False,
        )),
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(numeric_features)),
            ("cat", categorical_pipeline, list(categorical_features)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )

def split_data(df, test_size=TEST_SIZE, random_state=RANDOM_STATE):
    bins = pd.qcut(df[TARGET], q=STRATIFICATION_BINS, duplicates="drop")
    train, test = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=bins,
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)

def make_xy(df):
    missing = [column for column in FEATURE_COLUMNS + [TARGET] if column not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")
    return df[FEATURE_COLUMNS].copy(), df[TARGET].copy()

def load_split():
    train = pd.read_csv(PROCESSED / "train.csv")
    test = pd.read_csv(PROCESSED / "test.csv")
    return train, test
