import pandas as pd
import sys
from sklearn.metrics import mean_absolute_error
from src.final_model import train_ensemble, predict_ensemble

df = pd.read_csv("data/train_test.csv")
df["date"] = pd.to_datetime(df["date"])

# Test the hypothesis that negative weights are sign errors
if "--negative-as-missing" not in sys.argv:
    df["weight"] = pd.to_numeric(df["weight"], errors="coerce").abs()

features = [
    "distance", "weight", "equipment", "day_of_week",
    "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"
]

folds = [
    ("2025-05-01", "2025-07-01"),
    ("2025-07-01", "2025-09-01"),
    ("2025-09-01", "2025-11-01")
]

results = []

for half_life in ([30] if "--negative-as-missing" in sys.argv else [None, 30, 60, 90]):
    scores = []

    for start, end in folds:
        train = df[df["date"] < start]
        test = df[(df["date"] >= start) & (df["date"] < end)]

        bundle = train_ensemble(
            train,
            features=features,
            recency_days=half_life
        )

        predictions = predict_ensemble(test, bundle)

        mae = mean_absolute_error(test["posted_rate"], predictions)
        scores.append(mae)

        print(half_life, start, "MAE:", round(mae, 2), flush=True)

    results.append({
        "Half-life": str(half_life),
        "Fold 1": scores[0],
        "Fold 2": scores[1],
        "Fold 3": scores[2],
        "Selection MAE": sum(scores[:2]) / 2,
        "Overall MAE": sum(scores) / 3
    })

print(pd.DataFrame(results).sort_values("Selection MAE").to_string(index=False))