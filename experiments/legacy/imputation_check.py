import pandas as pd
from sklearn.metrics import mean_absolute_error
from src.preprocess import clean_data
from src.final_model import train_ensemble, predict_ensemble

df = clean_data(pd.read_csv("data/train_test.csv"))

folds = [
    ("2025-05-01", "2025-07-01"),
    ("2025-07-01", "2025-09-01"),
    ("2025-09-01", "2025-11-01")
]

strategies = ["native", "global_median", "equipment_median"]

for strategy in strategies:
    scores = []

    for start, end in folds:
        train = df[df["date"] < start].copy()
        test = df[(df["date"] >= start) & (df["date"] < end)].copy()

        median = train["weight"].median()

        if strategy == "global_median":
            train["weight"] = train["weight"].fillna(median)
            test["weight"] = test["weight"].fillna(median)

        elif strategy == "equipment_median":
            medians = train.groupby("equipment")["weight"].median()

            train["weight"] = train["weight"].fillna(
                train["equipment"].map(medians)
            ).fillna(median)

            test["weight"] = test["weight"].fillna(
                test["equipment"].map(medians)
            ).fillna(median)

        bundle = train_ensemble(train, tuned=False)
        predictions = predict_ensemble(test, bundle)

        mae = mean_absolute_error(test["posted_rate"], predictions)
        scores.append(mae)

        print(strategy, start, "MAE:", round(mae, 2), flush=True)

    print(strategy, "Average MAE:", round(sum(scores) / len(scores), 2))