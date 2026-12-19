import pandas as pd
import joblib
from src.final_model import predict_ensemble

bundle = joblib.load("freight_ensemble.joblib")

# Predict all validation loads
validation = pd.read_csv("data/validation.csv")
template = pd.read_csv("data/validation_predictions_template.csv")

if len(validation) != 12000 or len(template) != 12000:
    raise ValueError("Expected 12,000 validation records")

if validation["load_id"].duplicated().any() or template["load_id"].duplicated().any():
    raise ValueError("Duplicate load IDs")

if set(validation["load_id"]) != set(template["load_id"]):
    raise ValueError("Validation and template IDs do not match")

validation["predicted_rate"] = predict_ensemble(validation, bundle)

template["predicted_rate"] = template["load_id"].map(
    validation.set_index("load_id")["predicted_rate"]
).round(2)

template[["load_id", "predicted_rate"]].to_csv(
    "validation_predictions.csv", index=False
)

print("Validation predictions saved:", len(template))

# Predict December freight rates
december = pd.read_csv("data/december_chart_inputs.csv")

december["predicted_rate"] = predict_ensemble(december, bundle).round(2)

december.to_csv("data/december_chart_inputs.csv", index=False)

print("December predictions saved:", len(december))
print("All predictions completed successfully!")