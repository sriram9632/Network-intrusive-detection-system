import pandas as pd
import numpy as np
from pathlib import Path


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

FILE_NAME = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

input_path = RAW_DIR / FILE_NAME
output_path = PROCESSED_DIR / "ddos_cleaned.csv"


# --------------------------------------------------
# 2. Load raw dataset
# --------------------------------------------------

print("=" * 60)
print("DATA PREPROCESSING")
print("=" * 60)

print("\nLoading raw dataset...")

df = pd.read_csv(input_path)

print(f"Original shape: {df.shape}")


# --------------------------------------------------
# 3. Clean column names
# --------------------------------------------------

print("\nCleaning column names...")

df.columns = df.columns.str.strip()

print("Column names cleaned.")


# --------------------------------------------------
# 4. Replace infinite values
# --------------------------------------------------

print("\nChecking infinite values...")

numeric_columns = df.select_dtypes(include=np.number).columns

infinite_count = np.isinf(df[numeric_columns]).sum().sum()

print(f"Infinite values found: {infinite_count}")

df[numeric_columns] = df[numeric_columns].replace(
    [np.inf, -np.inf],
    np.nan
)


# --------------------------------------------------
# 5. Handle missing values
# --------------------------------------------------

print("\nChecking missing values...")

missing_before = df.isnull().sum().sum()

print(f"Missing values before cleaning: {missing_before}")

# Remove rows containing missing values
df = df.dropna()

missing_after = df.isnull().sum().sum()

print(f"Missing values after cleaning: {missing_after}")


# --------------------------------------------------
# 6. Remove duplicate rows
# --------------------------------------------------

print("\nChecking duplicate rows...")

duplicates_before = df.duplicated().sum()

print(f"Duplicate rows found: {duplicates_before}")

df = df.drop_duplicates()

duplicates_after = df.duplicated().sum()

print(f"Duplicate rows after cleaning: {duplicates_after}")


# --------------------------------------------------
# 7. Final shape
# --------------------------------------------------

print("\n--- FINAL DATASET ---")

print(f"Rows    : {df.shape[0]}")
print(f"Columns : {df.shape[1]}")


# --------------------------------------------------
# 8. Save processed dataset
# --------------------------------------------------

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

df.to_csv(output_path, index=False)

print("\nProcessed dataset saved successfully!")

print(f"Location: {output_path}")

import pandas as pd
import numpy as np

# --------------------------------------------------
# LOAD CLEANED DATA
# --------------------------------------------------

DATA_PATH = "../data/raw/Friday-WorkingHours-Afternoon-DDoS.pcap_ISCX.csv"

df = pd.read_csv(DATA_PATH)

# Remove leading/trailing spaces from column names
df.columns = df.columns.str.strip()

print("Original shape:", df.shape)

# --------------------------------------------------
# CLEAN DATA
# --------------------------------------------------

# Replace infinity values with NaN
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Remove rows containing missing values
df.dropna(inplace=True)

# Remove duplicate rows
df.drop_duplicates(inplace=True)

print("Cleaned shape:", df.shape)

# --------------------------------------------------
# CREATE TARGET
# --------------------------------------------------

df["Target"] = df["Label"].map({
    "BENIGN": 0,
    "DDoS": 1
})

# --------------------------------------------------
# SEPARATE FEATURES AND TARGET
# --------------------------------------------------

X = df.drop(columns=["Label", "Target"])

y = df["Target"]

print("\nFeature shape:", X.shape)
print("Target shape:", y.shape)

print("\nTarget distribution:")
print(y.value_counts())

print("\nPreprocessing completed successfully!")

# --------------------------------------------------
# TRAIN / TEST SPLIT
# --------------------------------------------------

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\n--- TRAIN / TEST SPLIT ---")

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)

print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)

print("\nTraining label distribution:")
print(y_train.value_counts())

print("\nTesting label distribution:")
print(y_test.value_counts())

# --------------------------------------------------
# FEATURE SCALING
# --------------------------------------------------

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

# Fit ONLY on training data
X_train_scaled = scaler.fit_transform(X_train)

# Use the same scaler on testing data
X_test_scaled = scaler.transform(X_test)

print("\n--- FEATURE SCALING ---")

print("Scaled X_train shape:", X_train_scaled.shape)
print("Scaled X_test shape:", X_test_scaled.shape)

print("\nFeature scaling completed successfully!")