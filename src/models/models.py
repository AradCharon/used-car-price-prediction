from pathlib import Path
import sys

import numpy as np

from sklearn.compose import TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parents[2]
PREPROCESSING_DIR = ROOT / "src" / "preprocessing"
if str(PREPROCESSING_DIR) not in sys.path:
    sys.path.insert(0, str(PREPROCESSING_DIR))

from preprocessing import build_preprocessor

RANDOM_STATE = 42
TUNING_SPLITS = 3
TUNING_SCORING = "neg_root_mean_squared_log_error"
SEARCH_ITERATIONS = 12

STAGES = {
    "stage1": "Baseline models",
    "stage2": "Tree-based models",
    "stage3": "Boosting models",
    "stage4": "Tuned random forests",
}

def wrap_pipeline(estimator):
    pipeline = Pipeline(steps=[
        ("preprocessor", build_preprocessor()),
        ("model", estimator),
    ])
    return TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
    )

def tuned(estimator, param_grid):
    search = GridSearchCV(
        wrap_pipeline(estimator),
        param_grid={f"regressor__model__{key}": value for key, value in param_grid.items()},
        cv=KFold(n_splits=TUNING_SPLITS, shuffle=True, random_state=RANDOM_STATE),
        scoring=TUNING_SCORING,
        n_jobs=1,
        refit=True,
    )
    return search

def randomized(estimator, param_distributions, n_iter=SEARCH_ITERATIONS):
    return RandomizedSearchCV(
        wrap_pipeline(estimator),
        param_distributions={
            f"regressor__model__{key}": value for key, value in param_distributions.items()
        },
        n_iter=n_iter,
        cv=KFold(n_splits=TUNING_SPLITS, shuffle=True, random_state=RANDOM_STATE),
        scoring=TUNING_SCORING,
        n_jobs=1,
        random_state=RANDOM_STATE,
        refit=True,
    )

def get_stage_one_models():
    return {
        "Dummy (Median)": {
            "family": "baseline",
            "estimator": wrap_pipeline(DummyRegressor(strategy="median")),
        },
        "Linear Regression": {
            "family": "linear",
            "estimator": wrap_pipeline(LinearRegression()),
        },
        "Ridge": {
            "family": "linear",
            "estimator": tuned(
                Ridge(random_state=RANDOM_STATE),
                {"alpha": [0.01, 0.1, 1.0, 3.0, 10.0, 30.0, 100.0]},
            ),
        },
        "Lasso": {
            "family": "linear",
            "estimator": tuned(
                Lasso(max_iter=50000, random_state=RANDOM_STATE),
                {"alpha": [0.00001, 0.00003, 0.0001, 0.0003, 0.001, 0.003, 0.01]},
            ),
        },
    }

def get_stage_two_models():
    return {
        "Decision Tree": {
            "family": "tree",
            "estimator": tuned(
                DecisionTreeRegressor(random_state=RANDOM_STATE),
                {
                    "max_depth": [6, 8, 10, 14, None],
                    "min_samples_leaf": [1, 5, 10],
                },
            ),
        },
        "Random Forest": {
            "family": "ensemble",
            "estimator": wrap_pipeline(
                RandomForestRegressor(
                    n_estimators=200,
                    max_features=0.33,
                    min_samples_leaf=2,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                )
            ),
        },
        "Extra Trees": {
            "family": "ensemble",
            "estimator": wrap_pipeline(
                ExtraTreesRegressor(
                    n_estimators=300,
                    max_features=0.5,
                    min_samples_leaf=1,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                )
            ),
        },
    }

def get_stage_three_models():
    return {
        "Gradient Boosting": {
            "family": "boosting",
            "estimator": wrap_pipeline(
                GradientBoostingRegressor(
                    n_estimators=300,
                    learning_rate=0.08,
                    max_depth=5,
                    min_samples_leaf=5,
                    subsample=0.8,
                    random_state=RANDOM_STATE,
                )
            ),
        },
        "HistGradientBoosting": {
            "family": "boosting",
            "estimator": randomized(
                HistGradientBoostingRegressor(random_state=RANDOM_STATE),
                {
                    "max_iter": [200, 400, 600],
                    "learning_rate": [0.03, 0.05, 0.08, 0.12],
                    "max_leaf_nodes": [15, 31, 63],
                    "min_samples_leaf": [10, 20, 40],
                    "l2_regularization": [0.0, 1.0, 10.0],
                    "max_depth": [None, 6, 10],
                },
            ),
        },
        "XGBoost": {
            "family": "boosting",
            "estimator": randomized(
                XGBRegressor(tree_method="hist", n_jobs=-1, random_state=RANDOM_STATE),
                {
                    "n_estimators": [300, 500, 800],
                    "learning_rate": [0.03, 0.05, 0.08, 0.12],
                    "max_depth": [3, 4, 6, 8],
                    "min_child_weight": [1, 3, 5],
                    "subsample": [0.7, 0.85, 1.0],
                    "colsample_bytree": [0.5, 0.7, 1.0],
                    "reg_lambda": [1.0, 5.0, 10.0],
                },
            ),
        },
        "LightGBM": {
            "family": "boosting",
            "estimator": randomized(
                LGBMRegressor(
                    n_jobs=-1, verbose=-1, subsample_freq=1, random_state=RANDOM_STATE
                ),
                {
                    "n_estimators": [300, 500, 800],
                    "learning_rate": [0.03, 0.05, 0.08, 0.12],
                    "num_leaves": [15, 31, 63],
                    "min_child_samples": [5, 10, 20, 40],
                    "subsample": [0.7, 0.85, 1.0],
                    "colsample_bytree": [0.5, 0.7, 1.0],
                    "reg_lambda": [0.0, 1.0, 5.0, 10.0],
                },
            ),
        },
    }

def get_stage_four_models():
    return {
        "Random Forest (tuned)": {
            "family": "ensemble",
            "estimator": randomized(
                RandomForestRegressor(n_jobs=-1, random_state=RANDOM_STATE),
                {
                    "n_estimators": [200, 300],
                    "max_features": [0.2, 0.33, 0.5, 0.7, 1.0],
                    "min_samples_leaf": [1, 2, 3, 5],
                    "max_depth": [None, 20, 30],
                },
                n_iter=8,
            ),
        },
        "Extra Trees (tuned)": {
            "family": "ensemble",
            "estimator": randomized(
                ExtraTreesRegressor(n_jobs=-1, random_state=RANDOM_STATE),
                {
                    "n_estimators": [300],
                    "max_features": [0.3, 0.5, 0.7, 1.0],
                    "min_samples_leaf": [1, 2, 3, 5],
                    "max_depth": [None, 20, 30],
                },
                n_iter=8,
            ),
        },
    }

def get_models(stage):
    if stage == "stage1":
        return get_stage_one_models()
    if stage == "stage2":
        return get_stage_two_models()
    if stage == "stage3":
        return get_stage_three_models()
    if stage == "stage4":
        return get_stage_four_models()
    raise ValueError(f"Unknown stage: {stage}")
