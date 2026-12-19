import pandas as pd
import numpy as np
import joblib

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from src.preprocess import clean_data, create_features

FEATURES = [
    "distance", "weight", "equipment", "pickup", "delivery",
    "month", "day", "day_of_week", "is_weekend",
    "route", "log_distance", "weekday_sin", "weekday_cos"
]

CATEGORICAL = ["equipment", "pickup", "delivery", "route"]


def prepare_inputs(df, categories=None, features=None):
    data = create_features(clean_data(df))

    if features is None:
        features = FEATURES

    X = data[features].copy()

    if categories is None:
        categories = {
            col: sorted(X[col].dropna().unique())
            for col in CATEGORICAL
        }

    for col in CATEGORICAL:
        X[col] = pd.Categorical(X[col], categories=categories[col])

    return X, categories

def train_ensemble(df, features=None, tunes=True):
    if features is None:
        features = FEATURES

    X, categories = prepare_inputs(df, features=features)

    target = pd.to_numeric(df["posted_rate"], errors="coerce")

    if not np.isfinite(target).all() or (target <= 0).any():
        raise ValueError("Training prices must be positive and finite")

    y = target / X["distance"]
    weights = X["distance"] / X["distance"].mean()

    xgb = XGBRegressor(
        n_estimators=800 if tuned else 500,
        max_depth=6,
        learning_rate=0.03 if tuned else 0.05,
        reg_lambda=5 if tuned else 1,
        objective="reg:absoluteerror",
        enable_categorical=True,
        tree_method="hist",
        random_state=42,
        n_jobs=4
    )

    lgb = LGBMRegressor(
        n_estimators=500,
        num_leaves=63 if tuned else 31,
        learning_rate=0.03 if tuned else 0.05,
        reg_lambda=5 if tuned else 0,
        objective="regression_l1",
        random_state=42,
        verbosity=-1,
        n_jobs=4
    )

    xgb.fit(X, y, sample_weight=weights)
    lgb.fit(X, y, sample_weight=weights)

    return {
        "xgboost": xgb,
        "lightgbm": lgb,
        "categories": categories,
        "features": list(features)
    }

def predict_ensemble(df, bundle):
    X, _ = prepare_inputs(
        df,
        bundle["categories"],
        features=bundle.get("features", FEATURES)
    )

    xgb_predictions = bundle["xgboost"].predict(X)
    lgb_predictions = bundle["lightgbm"].predict(X)

    rate_per_mile = (xgb_predictions + lgb_predictions) / 2
    predictions = rate_per_mile * X["distance"].to_numpy()

    if not np.isfinite(predictions).all() or (predictions <= 0).any():
        raise ValueError("Invalid freight predictions")

    return predictions

if __name__ == "__main__":
    df = pd.read_csv("data/train_test.csv")

    bundle = train_ensemble(df)

    joblib.dump(bundle, "freight_ensemble.joblib")

    print("Final ensemble trained and saved successfully!")