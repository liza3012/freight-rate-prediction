import pandas as pd
import numpy as np

from sklearn.metrics import mean_absolute_error
from src.config import FOLDS, GEO_FEATURES, RECENCY_DAYS
from src.final_model import (
    train_ensemble,
    predict_ensemble,
    prepare_geo_data,
    build_city_lookup
)

df = pd.read_csv("data/train_test.csv")
df["date"] = pd.to_datetime(df["date"])

groups = {
    "All features": [],
    "Without weight": ["weight"],
    "Without equipment": ["equipment"],
    "Without weekday": ["day_of_week"],
    "Without geography": [
        "pickup_lat", "pickup_lon",
        "delivery_lat", "delivery_lon"
    ]
}

results = []

for name, removed in groups.items():
    features = [f for f in GEO_FEATURES if f not in removed]
    scores = []

    for start, end in FOLDS[:2]:
        train = df[df["date"] < start]
        test = df[(df["date"] >= start) & (df["date"] < end)]

        lookup = build_city_lookup(train)

        bundle = train_ensemble(
            prepare_geo_data(train, lookup),
            features=features,
            recency_days=RECENCY_DAYS
        )

        bundle["coordinate_lookup"] = lookup

        predictions = predict_ensemble(test, bundle)
        scores.append(mean_absolute_error(
            test["posted_rate"], predictions
        ))

    results.append({
        "Configuration": name,
        "MAE": np.mean(scores)
    })

    print(name, round(np.mean(scores), 2), flush=True)

results = pd.DataFrame(results)
print(results.sort_values("MAE").to_string(index=False))
results.to_csv("ablation_results.csv", index=False)