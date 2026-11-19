import pandas as pd
from pathlib import Path


# Project's root directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Location of our raw dataset
DATA_DIR = BASE_DIR / "data" / "raw"

# We'll start with one CSV file
FILE_NAME = "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"

file_path = DATA_DIR / FILE_NAME


print("=" * 60)
print("NETWORK INTRUSION DETECTION SYSTEM")
print("=" * 60)

print("\nLoading dataset...")
print(f"File: {FILE_NAME}")

# Load the CSV
df = pd.read_csv(file_path)

print("\nDataset loaded successfully!")

print("\nShape:")
print(df.shape)

print("\nFirst 5 rows:")
print(df.head())

print("\nColumn names:")
print(df.columns.tolist())

print("\nDataset information:")
(df.info())

print("\nAttack labels:")
print(df[" Label"].value_counts())