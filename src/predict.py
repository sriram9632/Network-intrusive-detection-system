import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report


# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

DATA_PATH = "../data/processed/ddos_cleaned.csv"

df = pd.read_csv(DATA_PATH)

print("Dataset loaded!")
print("Dataset shape:", df.shape)


# --------------------------------------------------
# 2. CLEAN DATA
# --------------------------------------------------

df.columns = df.columns.str.strip()

# Replace infinity values
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Remove missing values
df.dropna(inplace=True)

# Remove duplicate rows
df.drop_duplicates(inplace=True)


# --------------------------------------------------
# 3. CREATE TARGET
# --------------------------------------------------

df["Target"] = df["Label"].map({
    "BENIGN": 0,
    "DDoS": 1
})


# --------------------------------------------------
# 4. PREPARE FEATURES
# --------------------------------------------------

X = df.drop(columns=["Label", "Target"])
y = df["Target"]


# --------------------------------------------------
# 5. TRAIN / TEST SPLIT
# --------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# --------------------------------------------------
# 6. FEATURE SCALING
# --------------------------------------------------

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)


# --------------------------------------------------
# 7. TRAIN RANDOM FOREST
# --------------------------------------------------

print("\nTraining Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train, y_train)

print("Model trained successfully!")


# --------------------------------------------------
# 8. TEST MODEL
# --------------------------------------------------

y_pred = model.predict(X_test)

print("\n--- MODEL PERFORMANCE ---")

print(classification_report(
    y_test,
    y_pred,
    target_names=["BENIGN", "DDoS"]
))


# --------------------------------------------------
# 9. PREDICTION FUNCTION
# --------------------------------------------------

def predict_traffic(row):

    # Convert input into DataFrame
    input_data = pd.DataFrame([row])

    # Make sure columns are in the same order
    input_data = input_data[X.columns]

    # Scale using the trained scaler
    input_scaled = scaler.transform(input_data)

    # Predict
    prediction = model.predict(input_scaled)[0]

    # Probability
    probability = model.predict_proba(input_scaled)[0]

    if prediction == 1:
        label = "DDoS"
        confidence = probability[1]
    else:
        label = "BENIGN"
        confidence = probability[0]

    return label, confidence


# --------------------------------------------------
# 10. TEST WITH ONE REAL DATA SAMPLE
# --------------------------------------------------

sample = X.iloc[0].to_dict()

label, confidence = predict_traffic(sample)

print("\n--- TEST PREDICTION ---")

print("Prediction:", label)
print("Confidence:", round(confidence * 100, 2), "%")


# --------------------------------------------------
# 11. FINAL RESULT
# --------------------------------------------------

if label == "DDoS":

    print("\n⚠️ DDoS ATTACK DETECTED!")

    print("Recommended action:")
    print("- Generate security alert")
    print("- Apply rate limiting")
    print("- Investigate source traffic")
    print("- Consider temporary blocking")

else:

    print("\n✅ BENIGN TRAFFIC")

    print("Traffic appears normal.")