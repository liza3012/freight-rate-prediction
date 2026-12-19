import pandas as pd
from catboost import CatBoostClassifier
from sklearn.metrics import roc_auc_score, average_precision_score
from src.preprocess import clean_data, create_features

df = create_features(clean_data(pd.read_csv("data/train_test.csv")))

rpm = df["posted_rate"] / df["distance"]
df["is_unusual"] = ((rpm < 1) | (rpm > 5)).astype(int)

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

for start, end in folds:
    train = df[df["date"] < start]
    test = df[(df["date"] >= start) & (df["date"] < end)]

    model = CatBoostClassifier(
        iterations=300,
        depth=4,
        learning_rate=0.05,
        cat_features=categorical,
        random_seed=42,
        verbose=False
    )

    model.fit(train[features], train["is_unusual"])

    probabilities = model.predict_proba(test[features])[:, 1]

    print("\nFold:", start)
    print("Anomaly frequency:", test["is_unusual"].mean())
    print("ROC-AUC:", roc_auc_score(test["is_unusual"], probabilities))
    print("Average precision:", average_precision_score(
        test["is_unusual"], probabilities
    ))