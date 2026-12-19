import pandas as pd
import numpy as np
import joblib

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from src.preprocess import clean_data, create_features, clean_weight
from src.config import GEO_FEATURES, XGB_PARAMS, LGB_PARAMS, RECENCY_DAYS
import json
from pathlib import Path
from importlib.metadata import version

# Original features for reproducing earlier experiments
FEATURES = [
    "distance", "weight", "equipment", "pickup", "delivery",
    "month", "day", "day_of_week", "is_weekend",
    "route", "log_distance", "weekday_sin", "weekday_cos"
]

CATEGORICAL = ["equipment", "pickup", "delivery", "route"]


def build_city_lookup(df):
    pickup = df[["pickup", "pickup_lat", "pickup_lon"]].copy()
    pickup.columns = ["city", "lat", "lon"]

    delivery = df[["delivery", "delivery_lat", "delivery_lon"]].copy()
    delivery.columns = ["city", "lat", "lon"]

    cities = pd.concat([pickup, delivery], ignore_index=True)

    return cities.groupby("city")[["lat", "lon"]].median().to_dict()


def prepare_geo_data(df, lookup):
    df = df.copy()

    df["weight"] = clean_weight(df["weight"], recover_negative=True)

    for location in ["pickup", "delivery"]:
        for coordinate in ["lat", "lon"]:
            column = f"{location}_{coordinate}"

            if column not in df.columns:
                df[column] = np.nan

            df[column] = pd.to_numeric(
                df[column], errors="coerce"
            ).fillna(df[location].map(lookup[coordinate]))

            limit = 90 if coordinate == "lat" else 180

            if (
                not np.isfinite(df[column]).all()
                or (df[column].abs() > limit).any()
            ):
                raise ValueError(
                    f"Missing or invalid coordinates in {column}"
                )

    return df


def prepare_inputs(df, categories=None, features=None):
    data = create_features(clean_data(df))

    if features is None:
        features = FEATURES

    X = data[features].copy()

    categorical = [
        col for col in CATEGORICAL if col in X.columns
    ]

    if categories is None:
        categories = {
            col: sorted(X[col].dropna().unique())
            for col in categorical
        }

    for col in categorical:
        X[col] = pd.Categorical(
            X[col], categories=categories[col]
        )

    return X, categories


def train_ensemble(df, features=None, tuned=True, recency_days=None):
    if features is None:
        features = FEATURES

    X, categories = prepare_inputs(df, features=features)

    target = pd.to_numeric(df["posted_rate"], errors="coerce")

    if not np.isfinite(target).all() or (target <= 0).any():
        raise ValueError("Training prices must be positive and finite")

    y = target / X["distance"]
    weights = X["distance"] / X["distance"].mean()

    if recency_days is not None:
        dates = pd.to_datetime(df["date"])
        age = (dates.max() - dates).dt.days
        weights = weights * (0.5 ** (age / recency_days))

    xgb_params = XGB_PARAMS.copy()
    lgb_params = LGB_PARAMS.copy()

    if not tuned:
        xgb_params.update(
            n_estimators=500,
            learning_rate=0.05,
            reg_lambda=1
        )

        lgb_params.update(
            num_leaves=31,
            learning_rate=0.05,
            reg_lambda=0
        )

    xgb = XGBRegressor(**xgb_params)
    lgb = LGBMRegressor(**lgb_params)

    xgb.fit(X, y, sample_weight=weights)
    lgb.fit(X, y, sample_weight=weights)

    return {
        "xgboost": xgb,
        "lightgbm": lgb,
        "categories": categories,
        "features": list(features)
    }

def train_geo_ensemble(df):
    lookup = build_city_lookup(df)
    data = prepare_geo_data(df, lookup)

    bundle = train_ensemble(
        data,
        features=GEO_FEATURES,
        recency_days=RECENCY_DAYS
    )

    bundle["coordinate_lookup"] = lookup

    rates = pd.to_numeric(data["posted_rate"]) / pd.to_numeric(data["distance"])

    bundle["fallback_rates"] = (
        rates.groupby(data["equipment"]).median().to_dict()
    )

    bundle["global_fallback_rate"] = float(rates.median())

    return bundle


def predict_ensemble(df, bundle):
    if "coordinate_lookup" in bundle:
        df = prepare_geo_data(
            df, bundle["coordinate_lookup"]
        )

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

    bundle = train_geo_ensemble(df)

    joblib.dump(bundle, "freight_ensemble.joblib")

    metadata = {
        "model": "XGBoost-LightGBM ensemble",
        "training_start": str(pd.to_datetime(df["date"]).min().date()),
        "training_end": str(pd.to_datetime(df["date"]).max().date()),
        "training_rows": len(df),
        "features": GEO_FEATURES,
        "recency_half_life": RECENCY_DAYS,
        "xgboost_params": XGB_PARAMS,
        "lightgbm_params": LGB_PARAMS,
        "library_versions": {
            name: version(name)
            for name in ["pandas", "numpy", "xgboost", "lightgbm"]
        }
    }

    Path("model_metadata.json").write_text(
        json.dumps(metadata, indent=4),
        encoding="utf-8"
    )

    print("Final geographic ensemble trained and saved successfully!")