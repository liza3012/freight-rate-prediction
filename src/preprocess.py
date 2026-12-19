import pandas as pd
import numpy as np

def validate_inputs(df):
    required = ["pickup", "delivery", "distance",
                "equipment", "weight", "date"]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    distance = pd.to_numeric(df["distance"], errors="coerce")

    if not np.isfinite(distance).all() or (distance <= 0).any():
        raise ValueError("Distance must be positive and finite")

    dates = pd.to_datetime(df["date"], errors="coerce")

    if dates.isna().any():
        raise ValueError("Invalid dates found")

    if df[["pickup", "delivery", "equipment"]].isna().any().any():
        raise ValueError("Missing location or equipment values")

def clean_weight(weight, recover_negative=False):
    weight = pd.to_numeric(weight, errors="coerce")

    if recover_negative:
        weight = weight.abs()

    return weight.where(
        (weight > 0) & np.isfinite(weight),
        np.nan
    )

def clean_data(df):
    validate_inputs(df)
    df = df.copy()

    df["distance"] = pd.to_numeric(df["distance"])
    df["weight"] = clean_weight(df["weight"])
    df["date"] = pd.to_datetime(df["date"])

    return df
    
def create_features(df):
    df = df.copy()
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["route"] = df["pickup"] + "_" + df["delivery"]

    df["log_distance"] = np.log1p(df["distance"])

    df["weekday_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["weekday_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)
    df["weight_per_mile"] = df["weight"] / df["distance"]

    df["weight_distance"] = df["weight"] * df["distance"]

    df["short_haul"] = (df["distance"] < 250).astype(int)
    return df