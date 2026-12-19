import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error
from src.final_model import (
    train_ensemble,
    train_geo_ensemble,
    predict_ensemble
)

df = pd.read_csv("data/train_test.csv")
df["date"] = pd.to_datetime(df["date"])

history = df[df["date"] < "2025-09-01"]
future = df[df["date"] >= "2025-09-01"]

cities = sorted(set(history["pickup"]) | set(history["delivery"]))

rng = np.random.default_rng(42)
hidden_cities = rng.choice(cities, size=8, replace=False)

train = history[
    ~history["pickup"].isin(hidden_cities)
    & ~history["delivery"].isin(hidden_cities)
]

test = future[
    future["pickup"].isin(hidden_cities)
    | future["delivery"].isin(hidden_cities)
]

print("Hidden cities:", hidden_cities)
print("Training records:", len(train))
print("Testing records:", len(test))

for name, trainer in [
    ("Original model", train_ensemble),
    ("Geographic model", train_geo_ensemble)
]:
    bundle = trainer(train)
    predictions = predict_ensemble(test, bundle)

    mae = mean_absolute_error(test["posted_rate"], predictions)

    print(name, "MAE:", round(mae, 2))