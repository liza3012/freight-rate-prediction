import unittest
import pandas as pd

from score import validate_predictions


class TestOutputs(unittest.TestCase):

    def test_valid_submission(self):
        predictions = pd.DataFrame({
            "load_id": [
                f"TE-{i:06d}" for i in range(1, 12001)
            ],
            "predicted_rate": 1500.0
        })

        validate_predictions(predictions)

    def test_invalid_submission(self):
        predictions = pd.DataFrame({
            "load_id": ["TE-000001"],
            "predicted_rate": [1500.0]
        })

        with self.assertRaises(SystemExit):
            validate_predictions(predictions)