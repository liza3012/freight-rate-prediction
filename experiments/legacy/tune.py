import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error
from src.preprocess import clean_data, create_features

df = create_features(clean_data(pd.read_csv("data/train_test.csv")))

features = [
    "distance", "weight", "equipment", "pickup", "delivery",
    "month", "day", "day_of_week", "is_weekend",
    "route", "log_distance", "weekday_sin", "weekday_cos"
]

categorical = ["equipment", "pickup", "delivery", "route"]

folds = [
    ("2025-05-01", "2025-07-01"),
    ("2025-07-01", "2025-09-01"),
    ("2025-09-01", "2025-11-01")
]

configs = [
    {"depth": 4, "iterations": 800, "learning_rate": 0.05},
    {"depth": 6, "iterations": 500, "learning_rate": 0.05},
    {"depth": 8, "iterations": 500, "learning_rate": 0.03},
    {"depth": 6, "iterations": 1000, "learning_rate": 0.03}
]

results = []

for config in configs:
    scores = []

    for start, end in folds:
        train = df[df["date"] < start]
        test = df[(df["date"] >= start) & (df["date"] < end)]

        model = CatBoostRegressor(
            **config,
            loss_function="MAE",
            cat_features=categorical,
            random_seed=42,
            verbose=False
        )

        model.fit(
            train[features],
            train["posted_rate"] / train["distance"],
            sample_weight=train["distance"] / train["distance"].mean()
        )

        predictions = model.predict(test[features]) * test["distance"]
        mae = mean_absolute_error(test["posted_rate"], predictions)
        scores.append(mae)

        print(start, "MAE:", round(mae, 2))

    average_mae = sum(scores) / len(scores)
    results.append({**config, "MAE": average_mae})

    print(config, "Average MAE:", round(average_mae, 2), flush=True)

print("\nFinal Results:")
print(pd.DataFrame(results).sort_values("MAE").to_string(index=False))