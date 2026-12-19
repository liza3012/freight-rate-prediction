import pandas as pd
from sklearn.metrics import mean_absolute_error
from src.preprocess import clean_data
from src.final_model import FEATURES, train_ensemble, predict_ensemble
from experiments.route_history import add_route_history

df = clean_data(pd.read_csv("data/train_test.csv"))

extended_features = FEATURES + ["historical_route_rpm"]

folds = [
    ("2025-05-01", "2025-07-01"),
    ("2025-07-01", "2025-09-01"),
    ("2025-09-01", "2025-11-01")
]

scores = []

for start, end in folds:
    train = df[df["date"] < start]
    test = df[(df["date"] >= start) & (df["date"] < end)]

    train, test = add_route_history(train, test)
    bundle = train_ensemble(train, features=extended_features, tuned=False)
    predictions = predict_ensemble(test, bundle)

    mae = mean_absolute_error(test["posted_rate"], predictions)
    scores.append(mae)

    print(start, "MAE:", round(mae, 2))

print("Average MAE:", round(sum(scores) / len(scores), 2))