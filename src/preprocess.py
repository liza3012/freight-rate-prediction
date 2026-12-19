import pandas as pd
import numpy as np

def clean_data(df):
    df = df.copy()
    df["weight"] = df["weight"].replace(0, np.nan)
    df.loc[df["weight"] < 0, "weight"] = np.nan
    df["date"] = pd.to_datetime(df["date"])
    return df

def create_features(df):
    df = df.copy()
    df["month"] = df["date"].dt.month
    df["day"] = df["date"].dt.day
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)

    return df