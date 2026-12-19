import pandas as pd
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error
from src.preprocess import clean_data, create_features
import matplotlib.pyplot as plt
import numpy as np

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

models = {
    "XGBoost": XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        objective="reg:absoluteerror",
        enable_categorical=True,
        tree_method="hist",
        random_state=42,
        n_jobs=4
    ),

    "LightGBM": LGBMRegressor(
        n_estimators=500,
        num_leaves=31,
        learning_rate=0.05,
        objective="regression_l1",
        random_state=42,
        verbosity=-1,
        n_jobs=4
    )
}

from sklearn.base import clone

results = []
importance_results = []
fold_predictions = {}
fold_targets = {}

for name, estimator in models.items():
    scores = []

    for start, end in folds:
        train = df[df["date"] < start]
        test = df[(df["date"] >= start) & (df["date"] < end)]

        X_train = train[features].copy()
        X_test = test[features].copy()

        # Encode categories using only training data
        for col in categorical:
            X_train[col] = X_train[col].astype("category")
            X_test[col] = pd.Categorical(
                X_test[col],
                categories=X_train[col].cat.categories
            )

        model = clone(estimator)

        model.fit(
            X_train,
            train["posted_rate"] / train["distance"],
            sample_weight=train["distance"] / train["distance"].mean()
        )

        if name == "LightGBM":
            importance = model.booster_.feature_importance(
                importance_type="gain"
            )
            importance_results.append(importance / importance.sum())

        predictions = model.predict(X_test) * test["distance"]

        fold_predictions[(name, start)] = predictions
        fold_targets[start] = test["posted_rate"]
        if name == "LightGBM":
            analysis = test.copy()
            analysis["predicted_rate"] = predictions
            analysis["absolute_error"] = abs(
                analysis["posted_rate"] - analysis["predicted_rate"]
            )

            analysis["rate_per_mile"] = (
                analysis["posted_rate"] / analysis["distance"]
            )

            unusual = (
                (analysis["rate_per_mile"] < 1) |
                (analysis["rate_per_mile"] > 5)
            )

            print("\nNormal loads MAE:",
                  analysis.loc[~unusual, "absolute_error"].mean())

            print("Unusual loads MAE:",
                  analysis.loc[unusual, "absolute_error"].mean())

            print("MAE by equipment:")
            print(analysis.groupby("equipment")["absolute_error"].mean())

        mae = mean_absolute_error(test["posted_rate"], predictions)
        scores.append(mae)

        print(name, start, "MAE:", round(mae, 2), flush=True)

    results.append({
        "Model": name,
        "Average MAE": sum(scores) / len(scores)
    })

print(pd.DataFrame(results).sort_values("Average MAE").to_string(index=False))

ensemble_scores = []

for start, end in folds:
    predictions = (
        fold_predictions[("XGBoost", start)] +
        fold_predictions[("LightGBM", start)]
    ) / 2

    mae = mean_absolute_error(fold_targets[start], predictions)
    ensemble_scores.append(mae)

    print("Ensemble:", start, "MAE:", round(mae, 2))

print("Ensemble Average MAE:", round(sum(ensemble_scores) / len(ensemble_scores), 2))

importance = pd.Series(
    np.mean(importance_results, axis=0),
    index=features
).sort_values()

print("\nFeature Importance:")
print(importance)

importance.plot(kind="barh", figsize=(10, 6))
plt.title("Average LightGBM Feature Importance")
plt.xlabel("Relative Importance (Gain)")
plt.tight_layout()
plt.savefig("scorer_results/feature_importance.png")
plt.show()