import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.preprocess import clean_data
from src.final_model import train_geo_ensemble, predict_ensemble, prepare_geo_data
from src.config import FOLDS

df = pd.read_csv("data/train_test.csv")
df["date"] = pd.to_datetime(df["date"])

folds = FOLDS

records = []

for start, end in folds:
    train = df[df["date"] < start]
    test = df[(df["date"] >= start) & (df["date"] < end)].copy()

    bundle = train_geo_ensemble(train)
    test["predicted_rate"] = predict_ensemble(test, bundle)

    test["error"] = test["predicted_rate"] - test["posted_rate"]
    test["absolute_error"] = test["error"].abs()

    records.append(test)

    print(start, "MAE:", test["absolute_error"].mean())

analysis = pd.concat(records, ignore_index=True)

print("\nOverall metrics:")
print("MAE:", mean_absolute_error(
    analysis["posted_rate"], analysis["predicted_rate"]
))
print("RMSE:", mean_squared_error(
    analysis["posted_rate"], analysis["predicted_rate"]
) ** 0.5)
print("R2:", r2_score(
    analysis["posted_rate"], analysis["predicted_rate"]
))

analysis["distance_group"] = pd.cut(
    analysis["distance"],
    bins=[0, 250, 500, 1000, 2000, 4000],
    labels=["0-250", "250-500", "500-1000", "1000-2000", "2000+"]
)

print("\nError by distance:")
print(analysis.groupby("distance_group", observed=True)["absolute_error"].agg(["count", "mean"]))

print("\nError by equipment:")
print(analysis.groupby("equipment")["absolute_error"].agg(["count", "mean"]))

print("\nPrediction bias by month:")
print(analysis.groupby(analysis["date"].dt.month)["error"].mean())

analysis["error_per_mile"] = (
    analysis["absolute_error"] / analysis["distance"]
)

print("\nError per mile by distance:")
print(analysis.groupby("distance_group", observed=True)["error_per_mile"].mean())

routes = analysis.groupby(["pickup", "delivery"])["absolute_error"].agg(["count", "mean"])

print("\nHighest-error routes with at least 10 records:")
print(routes[routes["count"] >= 10].sort_values("mean", ascending=False).head(10))

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from xgboost import DMatrix
from src.final_model import prepare_inputs

import joblib

bundle = joblib.load("freight_ensemble.joblib")
sample = pd.read_csv("data/validation.csv")

X, _ = prepare_inputs(
    prepare_geo_data(sample, bundle["coordinate_lookup"]),
    bundle["categories"],
    features=bundle["features"]
)

xgb_shap = bundle["xgboost"].get_booster().predict(
    DMatrix(X, enable_categorical=True),
    pred_contribs=True
)

lgb_shap = bundle["lightgbm"].predict(X, pred_contrib=True)

ensemble_shap = (xgb_shap + lgb_shap) / 2

dollar_shap = (
    ensemble_shap[:, :-1]
    * X["distance"].to_numpy()[:, None]
)

importance = pd.Series(
    np.abs(dollar_shap).mean(axis=0),
    index=X.columns
).sort_values()

print("\nSHAP Feature Importance:")
print(importance)

Path("scorer_results").mkdir(exist_ok=True)

importance.plot(kind="barh", figsize=(10, 6))
plt.title("Ensemble SHAP Feature Importance")
plt.xlabel("Mean Absolute SHAP Value ($ per load)")
plt.tight_layout()
plt.savefig("scorer_results/shap_importance.png")
contributions = pd.Series(
    ensemble_shap[0, :-1],
    index=X.columns
)

print("\nIndividual prediction explanation:")
print("Base rate per mile:", ensemble_shap[0, -1])
print(contributions.reindex(
    contributions.abs().sort_values(ascending=False).index
).head(5))

print("Reconstructed rate per mile:", ensemble_shap[0].sum())
print("Model rate per mile:",
      predict_ensemble(sample, bundle)[0] / sample.iloc[0]["distance"])
rpm = analysis["posted_rate"] / analysis["distance"]
unusual = (rpm < 1) | (rpm > 5)

print("\nUnusual loads:", unusual.sum())
print("Unusual percentage:", unusual.mean() * 100)

print("Normal loads MAE:",
      analysis.loc[~unusual, "absolute_error"].mean())

print("Unusual loads MAE:",
      analysis.loc[unusual, "absolute_error"].mean())

print("Unusual loads share of total absolute error:",
      analysis.loc[unusual, "absolute_error"].sum()
      / analysis["absolute_error"].sum() * 100)

import json

fold_mae = [
    float(record["absolute_error"].mean())
    for record in records
]

metrics = {
    "fold_mae": fold_mae,
    "average_fold_mae": float(np.mean(fold_mae)),
    "pooled_mae": float(analysis["absolute_error"].mean()),
    "rmse": float(mean_squared_error(
        analysis["posted_rate"], analysis["predicted_rate"]
    ) ** 0.5),
    "r2": float(r2_score(
        analysis["posted_rate"], analysis["predicted_rate"]
    )),
    "normal_load_mae": float(
        analysis.loc[~unusual, "absolute_error"].mean()
    ),
    "unusual_load_mae": float(
        analysis.loc[unusual, "absolute_error"].mean()
    ),
    "unusual_load_percentage": float(unusual.mean() * 100),
    "unusual_error_share": float(
        analysis.loc[unusual, "absolute_error"].sum()
        / analysis["absolute_error"].sum() * 100
    )
}

Path("metrics.json").write_text(
    json.dumps(metrics, indent=4),
    encoding="utf-8"
)

plt.close()
print("Metrics saved successfully!")