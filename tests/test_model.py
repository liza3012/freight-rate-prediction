import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from src.final_model import train_geo_ensemble, predict_ensemble
from src.inference import predict_batch


class TestModel(unittest.TestCase):

    def test_training_and_prediction(self):
        distance = np.linspace(100, 2000, 50)

        data = pd.DataFrame({
            "pickup": ["Lexington"] * 50,
            "delivery": ["Fort Wayne"] * 50,
            "pickup_lat": [36.99152] * 50,
            "pickup_lon": [-84.99876] * 50,
            "delivery_lat": [41.31561] * 50,
            "delivery_lon": [-85.36206] * 50,
            "equipment": ["Dry Van"] * 50,
            "distance": distance,
            "weight": np.linspace(15000, 40000, 50),
            "date": pd.date_range("2025-01-01", periods=50),
            "posted_rate": distance * 2.2 + 100
        })

        bundle = train_geo_ensemble(data)

        inputs = data.drop(columns=[
            "posted_rate",
            "pickup_lat", "pickup_lon",
            "delivery_lat", "delivery_lon"
        ]).head(5)

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.joblib"

            joblib.dump(bundle, path)
            loaded = joblib.load(path)

            predictions = predict_ensemble(inputs, loaded)

        self.assertEqual(len(predictions), 5)
        self.assertTrue(np.isfinite(predictions).all())
        self.assertTrue((predictions > 0).all())

        batch = data.head(4).copy()

        batch.loc[0, "pickup"] = "New City"
        batch.loc[1, "pickup"] = "Unknown City"
        batch.loc[1, ["pickup_lat", "pickup_lon"]] = np.nan
        batch.loc[2, "distance"] = -100

        result = predict_batch(batch, loaded)

        self.assertEqual(result["status"].tolist(), [
            "model",
            "fallback",
            "rejected_invalid_distance",
            "model"
        ])

        self.assertTrue(pd.isna(result.loc[2, "predicted_rate"]))
        self.assertGreater(result.loc[1, "predicted_rate"], 0)


if __name__ == "__main__":
    unittest.main()