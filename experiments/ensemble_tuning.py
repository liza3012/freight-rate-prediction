import pandas as pd
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error
from src.final_model import prepare_inputs
from src.preprocess import clean_data

df = clean_data(pd.read_csv("data/train_test.csv"))

folds = [
    ("2025-05-01", "2025-07-01"),
    ("2025-07-01", "2025-09-01"),
    ("2025-09-01", "2025-11-01")
]

xgb_configs = [
    {"max_depth": 6, "n_estimators": 500, "learning_rate": 0.05},
    {"max_depth": 4, "n_estimators": 800, "learning_rate": 0.03},
    {"max_depth": 6, "n_estimators": 800, "learning_rate": 0.03,
     "reg_lambda": 5}
]

lgb_configs = [
    {"num_leaves": 31, "n_estimators": 500, "learning_rate": 0.05},
    {"num_leaves": 15, "n_estimators": 800, "learning_rate": 0.03},
    {"num_leaves": 63, "n_estimators": 500, "learning_rate": 0.03,
     "reg_lambda": 5}
]
predictions_cache = {}
targets = {}

for start, end in folds:
    train = df[df["date"] < start]
    test = df[(df["date"] >= start) & (df["date"] < end)]

    X_train, categories = prepare_inputs(train)
    X_test, _ = prepare_inputs(test, categories)

    y = train["posted_rate"] / train["distance"]
    weights = train["distance"] / train["distance"].mean()

    targets[start] = test["posted_rate"]

    for i, config in enumerate(xgb_configs):
        model = XGBRegressor(
            **config,
            objective="reg:absoluteerror",
            enable_categorical=True,
            tree_method="hist",
            random_state=42,
            n_jobs=4
        )

        model.fit(X_train, y, sample_weight=weights)

        predictions_cache[("xgb", i, start)] = (
            model.predict(X_test) * test["distance"]
        )

        print("XGBoost", i, start, "Done", flush=True)

    for i, config in enumerate(lgb_configs):
        model = LGBMRegressor(
            **config,
            objective="regression_l1",
            random_state=42,
            verbosity=-1,
            n_jobs=4
        )

        model.fit(X_train, y, sample_weight=weights)

        predictions_cache[("lgb", i, start)] = (
            model.predict(X_test) * test["distance"]
        )

        print("LightGBM", i, start, "Done", flush=True)

results = []

for i in range(len(xgb_configs)):
    for j in range(len(lgb_configs)):
        for weight in [0.25, 0.5, 0.75]:
            scores = []

            for start, end in folds:
                predictions = (
                    weight * predictions_cache[("xgb", i, start)] +
                    (1 - weight) * predictions_cache[("lgb", j, start)]
                )

                scores.append(
                    mean_absolute_error(targets[start], predictions)
                )

            results.append({
                "XGB config": i,
                "LGB config": j,
                "XGB weight": weight,
                "LGB weight": 1 - weight,
                "MAE": sum(scores) / len(scores)
            })

results = pd.DataFrame(results).sort_values("MAE")

print("\nTop 10 configurations:")
print(results.head(10).to_string(index=False))