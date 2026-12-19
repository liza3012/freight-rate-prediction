import pandas as pd
from src.preprocess import clean_data, create_features
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from catboost import CatBoostRegressor

df = pd.read_csv("data/train_test.csv")
df = create_features(clean_data(df))

train = df[df["date"] < "2025-09-01"]
test = df[df["date"] >= "2025-09-01"]

print("Training records:", len(train))
print("Testing records:", len(test))

features = ["distance", "weight", "equipment", "pickup",
            "delivery", "month", "day", "day_of_week", "is_weekend"]

X_train = train[features]
y_train = train["posted_rate"]

X_test = test[features]
y_test = test["posted_rate"]

print(X_train.shape)
print(y_train.shape)

numeric_features = ["distance", "weight", "month",
                    "day", "day_of_week", "is_weekend"]

categorical_features = ["equipment", "pickup", "delivery"]

preprocessor = ColumnTransformer([
    ("num", SimpleImputer(strategy="median"), numeric_features),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

model.fit(X_train, y_train)

print("Model trained successfully!")

predictions = model.predict(X_test)

print("Predicted prices:", predictions[:5])
print("Actual prices:", y_test.head().values)

print("MAE:", mean_absolute_error(y_test, predictions))
print("RMSE:", mean_squared_error(y_test, predictions) ** 0.5)
print("R2 Score:", r2_score(y_test, predictions))

cat_model = CatBoostRegressor(
    iterations=500,
    depth=6,
    learning_rate=0.05,
    cat_features=categorical_features,
    random_seed=42,
    verbose=100
)

cat_model.fit(X_train, y_train)

cat_predictions = cat_model.predict(X_test)

print("\nCatBoost Results:")
print("MAE:", mean_absolute_error(y_test, cat_predictions))
print("RMSE:", mean_squared_error(y_test, cat_predictions) ** 0.5)
print("R2 Score:", r2_score(y_test, cat_predictions))

robust_model = CatBoostRegressor(
    iterations=500,
    depth=6,
    learning_rate=0.05,
    loss_function="MAE",
    cat_features=categorical_features,
    random_seed=42,
    verbose=100
)

robust_model.fit(X_train, y_train)

robust_predictions = robust_model.predict(X_test)

print("\nRobust CatBoost Results:")
print("MAE:", mean_absolute_error(y_test, robust_predictions))
print("RMSE:", mean_squared_error(y_test, robust_predictions) ** 0.5)
print("R2 Score:", r2_score(y_test, robust_predictions))

mile_model = CatBoostRegressor(
    iterations=500,
    depth=6,
    learning_rate=0.05,
    loss_function="MAE",
    cat_features=categorical_features,
    random_seed=42,
    verbose=100
)

mile_model.fit(X_train, y_train / X_train["distance"])

mile_predictions = mile_model.predict(X_test) * X_test["distance"]

print("\nRate Per Mile Model:")
print("MAE:", mean_absolute_error(y_test, mile_predictions))
print("RMSE:", mean_squared_error(y_test, mile_predictions) ** 0.5)
print("R2 Score:", r2_score(y_test, mile_predictions))

for name, data in [("Train", train), ("Test", test)]:
    print("\n", name)
    rpm = data["posted_rate"] / data["distance"]

    print("Market correlation:", rpm.corr(data["market_index"]))
    print("Quote correlation:", rpm.corr(data["quote_signal"]))

for month in [9, 10]:
    mask = X_test["month"] == month
    mae = mean_absolute_error(y_test[mask], mile_predictions[mask])
    print("Month:", month, "MAE:", mae)

mile_model.fit(df[features], df["posted_rate"] / df["distance"])
mile_model.save_model("freight_model.cbm")

print("Final model saved successfully!")