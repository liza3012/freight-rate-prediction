import pandas as pd

train = pd.read_csv("data/train_test.csv")
validation = pd.read_csv("data/validation.csv")

df = pd.concat([train, validation], ignore_index=True)

df["date"] = pd.to_datetime(df["date"])
df["month"] = df["date"].dt.month
df["rate_per_mile"] = df["posted_rate"] / df["distance"]

print(df.groupby("month")[
    ["rate_per_mile", "market_index", "quote_signal", "distance", "weight"]
].median().to_string())

for month, group in df[df["posted_rate"].notna()].groupby("month"):
    print(
        "Month:", month,
        "Quote correlation:", round(group["quote_signal"].corr(group["rate_per_mile"]), 3),
        "Market correlation:", round(group["market_index"].corr(group["rate_per_mile"]), 3)
    )

    known_cities = set(train["pickup"]) | set(train["delivery"])

unseen = (
    ~validation["pickup"].isin(known_cities) |
    ~validation["delivery"].isin(known_cities)
)

print("Unseen-city loads:", unseen.sum())
print("Percentage:", round(unseen.mean() * 100, 2))

new_cities = (
    set(validation["pickup"]) | set(validation["delivery"])
) - known_cities

print("New cities:", sorted(new_cities))