import unittest
import pandas as pd
from src.preprocess import clean_data, create_features


class TestPreprocessing(unittest.TestCase):

    def setUp(self):
        self.data = pd.DataFrame({
            "pickup": ["Lexington"],
            "delivery": ["Fort Wayne"],
            "distance": [360],
            "equipment": ["Dry Van"],
            "weight": [32000],
            "date": ["2025-12-01"]
        })

    def test_invalid_weight(self):
        self.data["weight"] = -100
        result = clean_data(self.data)
        self.assertTrue(result["weight"].isna().all())

    def test_invalid_distance(self):
        self.data["distance"] = 0
        with self.assertRaises(ValueError):
            clean_data(self.data)

    def test_missing_column(self):
        with self.assertRaises(ValueError):
            clean_data(self.data.drop(columns=["equipment"]))

    def test_date_features(self):
        result = create_features(clean_data(self.data))
        self.assertEqual(result["month"].iloc[0], 12)
        self.assertEqual(result["day_of_week"].iloc[0], 0)
        self.assertEqual(result["is_weekend"].iloc[0], 0)