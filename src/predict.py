import pandas as pd
from catboost import CatBoostRegressor
from preprocess import clean_data, create_features

model = CatBoostRegressor()
model.load_model("freight_model.cbm")

validation = pd.read_csv("data/validation.csv")
validation = create_features(clean_data(validation))

print("Validation records:", len(validation))

features = ["distance", "weight", "equipment", "pickup",
            "delivery", "month", "day", "day_of_week", "is_weekend"]

validation["predicted_rate"] = model.predict(validation[features]) * validation["distance"]

print(validation[["load_id", "predicted_rate"]].head())

template = pd.read_csv("data/validation_predictions_template.csv")

template["predicted_rate"] = template["load_id"].map(
    validation.set_index("load_id")["predicted_rate"]
).round(2)

template.to_csv("validation_predictions.csv", index=False)

print("Predictions saved:", len(template))
print("Missing predictions:", template["predicted_rate"].isnull().sum())

december = pd.read_csv("data/december_chart_inputs.csv")
december = create_features(clean_data(december))

december["predicted_rate"] = (
    model.predict(december[features]) * december["distance"]
).round(2)

print(december[["date", "predicted_rate"]])

columns = ["pickup", "delivery", "distance", "equipment",
           "weight", "date", "predicted_rate"]

december[columns].to_csv("data/december_chart_inputs.csv", index=False)

print("December predictions saved!")