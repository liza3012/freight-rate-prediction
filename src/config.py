RANDOM_SEED = 42
RECENCY_DAYS = 30
N_JOBS = 4

FOLDS = [
    ("2025-05-01", "2025-07-01"),
    ("2025-07-01", "2025-09-01"),
    ("2025-09-01", "2025-11-01")
]

GEO_FEATURES = [
    "distance", "weight", "equipment", "day_of_week",
    "pickup_lat", "pickup_lon",
    "delivery_lat", "delivery_lon"
]

XGB_PARAMS = {
    "n_estimators": 800,
    "max_depth": 6,
    "learning_rate": 0.03,
    "reg_lambda": 5,
    "objective": "reg:absoluteerror",
    "enable_categorical": True,
    "tree_method": "hist",
    "random_state": RANDOM_SEED,
    "n_jobs": N_JOBS
}

LGB_PARAMS = {
    "n_estimators": 500,
    "num_leaves": 63,
    "learning_rate": 0.03,
    "reg_lambda": 5,
    "objective": "regression_l1",
    "random_state": RANDOM_SEED,
    "verbosity": -1,
    "n_jobs": N_JOBS
}