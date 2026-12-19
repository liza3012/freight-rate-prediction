import numpy as np
import pandas as pd

from src.final_model import predict_ensemble

def predict_batch(df, bundle):
    distance = pd.to_numeric(df["distance"], errors="coerce")
    valid_distance = np.isfinite(distance) & (distance > 0)

    valid = (
        valid_distance
        & pd.to_datetime(df["date"], errors="coerce").notna()
        & df[["pickup", "delivery", "equipment"]].notna().all(axis=1)
    )

    lookup = bundle["coordinate_lookup"]

    for location in ["pickup", "delivery"]:
        for coordinate in ["lat", "lon"]:
            column = f"{location}_{coordinate}"

            values = (
                pd.to_numeric(df[column], errors="coerce")
                if column in df.columns
                else pd.Series(np.nan, index=df.index)
            )

            values = values.fillna(df[location].map(lookup[coordinate]))
            limit = 90 if coordinate == "lat" else 180

            valid &= np.isfinite(values) & (values.abs() <= limit)

    result = pd.DataFrame(index=df.index)
    result["predicted_rate"] = np.nan
    result["status"] = "rejected_invalid_distance"

    if valid.any():
        result.loc[valid, "predicted_rate"] = predict_ensemble(
            df.loc[valid], bundle
        )
        result.loc[valid, "status"] = "model"

    fallback = valid_distance & ~valid

    rates = df["equipment"].map(bundle["fallback_rates"])
    rates = rates.fillna(bundle["global_fallback_rate"])

    result.loc[fallback, "predicted_rate"] = (
        rates[fallback] * distance[fallback]
    )

    result.loc[fallback, "status"] = "fallback"

    return result