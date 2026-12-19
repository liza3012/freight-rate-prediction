import pandas as pd
import joblib

from src.inference import predict_batch


def checked_predictions(df, bundle):
    result = predict_batch(df, bundle)
    print(result["status"].value_counts())

    if result["predicted_rate"].isna().any():
        raise ValueError("Some loads require manual distance correction")

    return result["predicted_rate"]


def predict_validation(bundle):
    validation = pd.read_csv("data/validation.csv")
    template = pd.read_csv("data/validation_predictions_template.csv")

    for df in [validation, template]:
        if len(df) != 12000:
            raise ValueError("Expected 12,000 records")

        if df["load_id"].isna().any() or df["load_id"].duplicated().any():
            raise ValueError("Missing or duplicate load IDs")

    if set(validation["load_id"]) != set(template["load_id"]):
        raise ValueError("Load IDs do not match")

    validation["predicted_rate"] = checked_predictions(validation, bundle)

    template["predicted_rate"] = template["load_id"].map(
        validation.set_index("load_id")["predicted_rate"]
    ).round(2)

    template[["load_id", "predicted_rate"]].to_csv(
        "validation_predictions.csv", index=False
    )

    print("Validation predictions saved:", len(template))


def predict_december(bundle):
    december = pd.read_csv("data/december_chart_inputs.csv")

    december["predicted_rate"] = checked_predictions(
        december, bundle
    ).round(2)

    december.to_csv("december_predictions.csv", index=False)

    print("December predictions saved:", len(december))


def main():
    bundle = joblib.load("freight_ensemble.joblib")

    predict_validation(bundle)
    predict_december(bundle)

    print("All predictions completed successfully!")


if __name__ == "__main__":
    main()