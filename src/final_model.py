import pandas as pd
import numpy as np
import joblib

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from src.preprocess import clean_data, create_features


# Original features for reproducing earlier experiments
FEATURES = [
    "distance", "weight", "equipment", "pickup", "delivery",
    "month", "day", "day_of_week", "is_weekend",
    "route", "log_distance", "weekday_sin", "weekday_cos"
]

CATEGORICAL = ["equipment", "pickup", "delivery", "route"]

# Selected features for the final geographic model
GEO_FEATURES = [
    "distance", "weight", "equipment", "day_of_week",
    "pickup_lat", "pickup_lon",
    "delivery_lat", "delivery_lon"
]


def build_city_lookup(df):
    pickup = df[["pickup", "pickup_lat", "pickup_lon"]].copy()
    pickup.columns = ["city", "lat", "lon"]

    delivery = df[["delivery", "delivery_lat", "delivery_lon"]].copy()
    delivery.columns = ["city", "lat", "lon"]

    cities = pd.concat([pickup, delivery], ignore_index=True)

    return cities.groupby("city")[["lat", "lon"]].median().to_dict()


def prepare_geo_data(df, lookup):
    df = df.copy()

    df["weight"] = pd.to_numeric(
        df["weight"], errors="coerce"
    ).abs()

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


def train_geo_ensemble(df):
    lookup = build_city_lookup(df)
    data = prepare_geo_data(df, lookup)

    bundle = train_ensemble(
        data,
        features=GEO_FEATURES,
        recency_days=30
    )

    bundle["coordinate_lookup"] = lookup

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

    print("Final geographic ensemble trained and saved successfully!")