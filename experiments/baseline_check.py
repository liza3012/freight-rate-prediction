import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

from src.preprocess import clean_data, create_features
from src.final_model import FEATURES, CATEGORICAL

df = create_features(clean_data(pd.read_csv("data/train_test.csv")))

numeric = [col for col in FEATURES if col not in CATEGORICAL]

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric),
    ("cat", OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=10
    ), CATEGORICAL)
])

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=16,
        max_features=0.5,
        random_state=42,
        n_jobs=4
    )
}

folds = [
    ("2025-05-01", "2025-07-01"),
    ("2025-07-01", "2025-09-01"),
    ("2025-09-01", "2025-11-01")
]


from sklearn.base import clone

results = []

for name in ["Median Baseline", *models.keys()]:
    scores = []

    for start, end in folds:
        train = df[df["date"] < start]
        test = df[(df["date"] >= start) & (df["date"] < end)]

        target = train["posted_rate"] / train["distance"]

        if name == "Median Baseline":
            predictions = target.median() * test["distance"]

        else:
            model = Pipeline([
                ("preprocessor", clone(preprocessor)),
                ("regressor", clone(models[name]))
            ])

            model.fit(train[FEATURES], target)

            predictions = model.predict(test[FEATURES]) * test["distance"]

        mae = mean_absolute_error(test["posted_rate"], predictions)
        scores.append(mae)

        print(name, start, "MAE:", round(mae, 2), flush=True)

    results.append({
        "Model": name,
        "Average MAE": sum(scores) / len(scores)
    })

print(pd.DataFrame(results).sort_values("Average MAE").to_string(index=False))