import pandas as pd
import matplotlib.pyplot as plt

# Loading the datasets
df = pd.read_csv("data/train_test.csv")
validation = pd.read_csv("data/validation.csv")
december = pd.read_csv("data/december_chart_inputs.csv")
template = pd.read_csv("data/validation_predictions_template.csv")

# Understanding the training data
print("First five rows:")
print(df.head())

print("\nDataset size:", df.shape)
df.info()

# Checking missing values
print("\nMissing values:")
print(df.isnull().sum())

# Checking numerical values
print("\nDataset statistics:")
print(df.describe().T.to_string())

# Checking invalid weights and duplicates
print("\nInvalid weights:", (df["weight"] <= 0).sum())
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate IDs:", df["load_id"].duplicated().sum())

# Converting dates
df["date"] = pd.to_datetime(df["date"])
validation["date"] = pd.to_datetime(validation["date"])

print("\nTraining dates:")
print(df["date"].min(), df["date"].max())

# Understanding equipment types
print("\nEquipment count:")
print(df["equipment"].value_counts())

print("\nAverage price by equipment:")
print(df.groupby("equipment")["posted_rate"].mean())

# Checking correlation with freight rate
print("\nCorrelation:")
print(df.corr(numeric_only=True)["posted_rate"].sort_values(ascending=False))

# Calculating rate per mile to investigate outliers
df["rate_per_mile"] = df["posted_rate"] / df["distance"]

print("\nRate per mile statistics:")
print(df["rate_per_mile"].describe())

print("Rates below $1:", (df["rate_per_mile"] < 1).sum())
print("Rates above $5:", (df["rate_per_mile"] > 5).sum())

# Checking monthly price changes
print("\nAverage monthly rate per mile:")
print(df.groupby(df["date"].dt.month)["rate_per_mile"].mean())

# Checking validation data
print("\nValidation dates:")
print(validation["date"].min(), validation["date"].max())

print("\nValidation missing values:")
print(validation.isnull().sum())

print("Invalid validation weights:", (validation["weight"] <= 0).sum())

# Checking December input columns
print("\nDecember columns:")
print(december.columns.tolist())

# Making sure validation and template IDs match
print("\nIDs match:", set(validation["load_id"]) == set(template["load_id"]))

# Distance and freight rate graph
plt.figure()
plt.scatter(df["distance"], df["posted_rate"], alpha=0.2)
plt.xlabel("Distance")
plt.ylabel("Freight Rate")
plt.title("Distance vs Freight Rate")

# Rate per mile distribution
plt.figure()
plt.hist(df["rate_per_mile"], bins=100)
plt.xlabel("Rate per Mile")
plt.ylabel("Number of Loads")
plt.title("Distribution of Freight Rates per Mile")

plt.show()