import pandas as pd
from pathlib import Path


# --------------------------------------------------
# 1. Find project directory
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data" / "raw"

FILE_NAME = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

file_path = DATA_DIR / FILE_NAME


# --------------------------------------------------
# 2. Load dataset
# --------------------------------------------------

print("=" * 60)
print("EXPLORATORY DATA ANALYSIS")
print("=" * 60)

print("\nLoading dataset...")

df = pd.read_csv(file_path)

print("Dataset loaded successfully!")


# --------------------------------------------------
# 3. Dataset shape
# --------------------------------------------------

print("\n--- DATASET SHAPE ---")

print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")


# --------------------------------------------------
# 4. Column names
# --------------------------------------------------

print("\n--- COLUMN NAMES ---")

for i, column in enumerate(df.columns, start=1):
    print(f"{i}. {column}")


# --------------------------------------------------
# 5. Data types
# --------------------------------------------------

print("\n--- DATA TYPES ---")

print(df.dtypes.value_counts())


# --------------------------------------------------
# 6. Missing values
# --------------------------------------------------

print("\n--- MISSING VALUES ---")

missing_values = df.isnull().sum()

print(
    missing_values[missing_values > 0]
)

print(
    f"\nTotal missing values: {df.isnull().sum().sum()}"
)


# --------------------------------------------------
# 7. Duplicate rows
# --------------------------------------------------

print("\n--- DUPLICATES ---")

duplicate_count = df.duplicated().sum()

print(f"Duplicate rows: {duplicate_count}")


# --------------------------------------------------
# 8. Label distribution
# --------------------------------------------------

print("\n--- LABEL DISTRIBUTION ---")

print(df[" Label"].value_counts())


# --------------------------------------------------
# 9. Label percentages
# --------------------------------------------------

print("\n--- LABEL PERCENTAGES ---")

label_percentage = df[" Label"].value_counts(normalize=True) * 100

print(label_percentage)


# --------------------------------------------------
# 10. Statistical summary
# --------------------------------------------------

print("\n--- STATISTICAL SUMMARY ---")

print(df.describe())
# --------------------------------------------------
# 11. Infinite values
# --------------------------------------------------

print("\n--- INFINITE VALUES ---")

import numpy as np

infinite_values = np.isinf(df.select_dtypes(include=np.number)).sum()

print(infinite_values[infinite_values > 0])

print(
    f"Total infinite values: {infinite_values.sum()}"
)


# --------------------------------------------------
# 12. Duplicate rows
# --------------------------------------------------

print("\n--- DUPLICATE ROWS ---")

print(f"Duplicate rows: {df.duplicated().sum()}")


# --------------------------------------------------
# 13. Constant columns
# --------------------------------------------------

print("\n--- CONSTANT COLUMNS ---")

constant_columns = [
    column
    for column in df.columns
    if df[column].nunique() <= 1
]

print(constant_columns)


# --------------------------------------------------
# 14. Unique values in Label
# --------------------------------------------------

print("\n--- UNIQUE LABELS ---")

print(df[" Label"].unique())

# --------------------------------------------------
# 15. Basic visualizations
# --------------------------------------------------

import matplotlib.pyplot as plt


# Label distribution
plt.figure(figsize=(8, 5))

df[" Label"].value_counts().plot(kind="bar")

plt.title("Network Traffic Label Distribution")
plt.xlabel("Traffic Type")
plt.ylabel("Number of Flows")

plt.tight_layout()
plt.show()

# --------------------------------------------------
# 16. Load cleaned dataset
# --------------------------------------------------

processed_path = (
    BASE_DIR
    / "data"
    / "processed"
    / "ddos_cleaned.csv"
)

clean_df = pd.read_csv(processed_path)

print("\n--- CLEANED DATASET ---")

print(f"Shape: {clean_df.shape}")

print("\nColumns:")
print(clean_df.columns.tolist())


# --------------------------------------------------
# 17. Label distribution
# --------------------------------------------------

print("\n--- CLEANED LABEL DISTRIBUTION ---")

print(clean_df["Label"].value_counts())


# --------------------------------------------------
# 18. Visualize label distribution
# --------------------------------------------------

plt.figure(figsize=(8, 5))

clean_df["Label"].value_counts().plot(kind="bar")

plt.title("Network Traffic Label Distribution")

plt.xlabel("Traffic Type")

plt.ylabel("Number of Flows")

plt.tight_layout()

plt.show()
# --------------------------------------------------
# 19. Compare numerical features by label
# --------------------------------------------------

print("\n--- FEATURE COMPARISON ---")

numeric_features = clean_df.select_dtypes(
    include=np.number
).columns

feature_means = clean_df.groupby("Label")[numeric_features].mean()

print(feature_means.T.head(20))
# --------------------------------------------------
# 20. Correlation with target
# --------------------------------------------------

print("\n--- FEATURE CORRELATION WITH TARGET ---")

# Create numerical target
clean_df["Target"] = (
    clean_df["Label"]
    .map({
        "BENIGN": 0,
        "DDoS": 1
    })
)

# Get numerical features
numeric_features = clean_df.select_dtypes(
    include=np.number
).columns

# Remove Target itself
numeric_features = numeric_features.drop("Target")

# Calculate correlation
correlations = clean_df[numeric_features].corrwith(
    clean_df["Target"]
)

# Sort by absolute correlation
correlations = correlations.abs().sort_values(
    ascending=False
)

print("\nTop 20 features:")
print(correlations.head(20))

# --------------------------------------------------
# 20. Correlation with target
# --------------------------------------------------

print("\n--- FEATURE CORRELATION WITH TARGET ---")

# Create numerical target
clean_df["Target"] = (
    clean_df["Label"]
    .map({
        "BENIGN": 0,
        "DDoS": 1
    })
)

# Get numerical features
numeric_features = clean_df.select_dtypes(
    include=np.number
).columns

# Remove Target itself
numeric_features = numeric_features.drop("Target")

# Calculate correlation
correlations = clean_df[numeric_features].corrwith(
    clean_df["Target"]
)

# Sort by absolute correlation
correlations = correlations.abs().sort_values(
    ascending=False
)

print("\nTop 20 features:")
print(correlations.head(20))
# --------------------------------------------------
# 21. HIGHLY CORRELATED FEATURE PAIRS
# --------------------------------------------------

print("\n--- HIGHLY CORRELATED FEATURE PAIRS ---")

# Calculate correlation between features
feature_corr = clean_df[numeric_features].corr().abs()

# Keep only the upper triangle
upper_triangle = feature_corr.where(
    np.triu(np.ones(feature_corr.shape), k=1).astype(bool)
)

# Find feature pairs with correlation >= 0.90
high_corr_pairs = []

for column in upper_triangle.columns:
    for row in upper_triangle.index:
        correlation_value = upper_triangle.loc[row, column]

        if pd.notna(correlation_value) and correlation_value >= 0.90:
            high_corr_pairs.append(
                (row, column, correlation_value)
            )

# Convert to DataFrame
high_corr_df = pd.DataFrame(
    high_corr_pairs,
    columns=["Feature 1", "Feature 2", "Correlation"]
)

# Sort from highest to lowest correlation
high_corr_df = high_corr_df.sort_values(
    by="Correlation",
    ascending=False
)

print(high_corr_df)

print("\nNumber of highly correlated feature pairs:",
      len(high_corr_df))