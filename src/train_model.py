
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "processed" / "ddos_cleaned.csv"

MODEL_PATH = BASE_DIR / "models" / "ids_model_42.joblib"

print("Dataset path:", DATA_PATH)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

df = pd.read_csv(DATA_PATH)

print("\nDataset loaded!")
print("Original shape:", df.shape)


# --------------------------------------------------
# 3. PREPARE DATA
# --------------------------------------------------

df.columns = df.columns.str.strip()

# Remove infinity values
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# Remove missing values
df.dropna(inplace=True)

# Remove duplicates
df.drop_duplicates(inplace=True)

print("Cleaned dataset shape:", df.shape)


# --------------------------------------------------
# 4. CREATE TARGET
# --------------------------------------------------

df["Target"] = df["Label"].map({
    "BENIGN": 0,
    "DDoS": 1
})

# Remove rows with unexpected labels, if any
df.dropna(subset=["Target"], inplace=True)

df["Target"] = df["Target"].astype(int)


# --------------------------------------------------
# 5. X AND y
# --------------------------------------------------

X = df.drop(columns=["Label", "Target"])
y = df["Target"]

print("\nOriginal number of features:", X.shape[1])


# --------------------------------------------------
# 6. TRAIN / TEST SPLIT
# --------------------------------------------------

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

print("\nTraining label distribution:")
print(y_train.value_counts())

print("\nTesting label distribution:")
print(y_test.value_counts())


# --------------------------------------------------
# 7. BASELINE FEATURE SCALING
# --------------------------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\n--- BASELINE FEATURE SCALING ---")
print("Scaling completed!")


# --------------------------------------------------
# 8. BASELINE RANDOM FOREST MODEL
# --------------------------------------------------

print("\nTraining baseline Random Forest...")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X_train_scaled, y_train)

print("Baseline training completed!")


# --------------------------------------------------
# 9. BASELINE PREDICTION
# --------------------------------------------------

y_pred = model.predict(X_test_scaled)


# --------------------------------------------------
# 10. BASELINE MODEL EVALUATION
# --------------------------------------------------

accuracy = accuracy_score(y_test, y_pred)

print("\n--- BASELINE MODEL RESULTS ---")

print("Accuracy:", accuracy)

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=["BENIGN", "DDoS"]
    )
)


# --------------------------------------------------
# 11. BASELINE FEATURE IMPORTANCE
# --------------------------------------------------

feature_importance = pd.Series(
    model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

print("\n--- TOP 20 BASELINE FEATURE IMPORTANCE ---")
print(feature_importance.head(20))


# --------------------------------------------------
# 12. BASELINE 5-FOLD CROSS-VALIDATION
# --------------------------------------------------

print("\n--- BASELINE 5-FOLD CROSS-VALIDATION ---")

cv_model = Pipeline([
    ("scaler", StandardScaler()),
    (
        "random_forest",
        RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )
    )
])

cv_scores = cross_val_score(
    cv_model,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

print("Cross-validation scores:", cv_scores)
print("Mean CV accuracy:", cv_scores.mean())
print("Standard deviation:", cv_scores.std())


# --------------------------------------------------
# 13. FEATURE REDUCTION
# --------------------------------------------------

print("\n--- FEATURE REDUCTION ---")

# Calculate absolute correlation using training data only
feature_corr = X_train.corr().abs()

# Keep only upper triangle
upper_triangle = feature_corr.where(
    np.triu(
        np.ones(feature_corr.shape),
        k=1
    ).astype(bool)
)

# Identify highly correlated features
correlated_features = [
    column
    for column in upper_triangle.columns
    if any(upper_triangle[column] >= 0.90)
]

# Select the remaining features
selected_features = [
    column
    for column in X_train.columns
    if column not in correlated_features
]

print("Original features:", X_train.shape[1])
print("Features removed:", len(correlated_features))
print("Selected features:", len(selected_features))

# Create reduced datasets with the same feature order
X_train_reduced = X_train[selected_features].copy()
X_test_reduced = X_test[selected_features].copy()

print("Reduced training shape:", X_train_reduced.shape)
print("Reduced testing shape:", X_test_reduced.shape)


# --------------------------------------------------
# 14. SCALE REDUCED FEATURES
# --------------------------------------------------

reduced_scaler = StandardScaler()

X_train_reduced_scaled = reduced_scaler.fit_transform(
    X_train_reduced
)

X_test_reduced_scaled = reduced_scaler.transform(
    X_test_reduced
)

print("\n--- REDUCED FEATURE SCALING ---")
print("Reduced scaling completed!")


# --------------------------------------------------
# 15. TRAIN REDUCED RANDOM FOREST
# --------------------------------------------------

print("\nTraining reduced Random Forest...")

reduced_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

reduced_model.fit(
    X_train_reduced_scaled,
    y_train
)

print("Reduced model training completed!")


# --------------------------------------------------
# 16. REDUCED MODEL EVALUATION
# --------------------------------------------------

reduced_pred = reduced_model.predict(
    X_test_reduced_scaled
)

reduced_accuracy = accuracy_score(
    y_test,
    reduced_pred
)

reduced_cm = confusion_matrix(
    y_test,
    reduced_pred
)

reduced_report = classification_report(
    y_test,
    reduced_pred,
    target_names=["BENIGN", "DDoS"],
    output_dict=True
)

print("\n--- REDUCED MODEL RESULTS ---")

print("Reduced Model Accuracy:", reduced_accuracy)

print("\nReduced Model Confusion Matrix:")
print(reduced_cm)

print("\nReduced Model Classification Report:")
print(
    classification_report(
        y_test,
        reduced_pred,
        target_names=["BENIGN", "DDoS"]
    )
)


# --------------------------------------------------
# 17. REDUCED MODEL 5-FOLD CROSS-VALIDATION
# --------------------------------------------------

print("\n--- REDUCED MODEL 5-FOLD CROSS-VALIDATION ---")

reduced_cv_model = Pipeline([
    ("scaler", StandardScaler()),
    (
        "random_forest",
        RandomForestClassifier(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        )
    )
])

reduced_cv_scores = cross_val_score(
    reduced_cv_model,
    X_train_reduced,
    y_train,
    cv=5,
    scoring="accuracy",
    n_jobs=-1
)

print("Reduced CV scores:", reduced_cv_scores)
print("Reduced Mean CV accuracy:", reduced_cv_scores.mean())
print("Reduced CV Standard deviation:", reduced_cv_scores.std())


# --------------------------------------------------
# 18. BASELINE VS REDUCED MODEL
# --------------------------------------------------

print("\n--- BASELINE VS REDUCED MODEL ---")

print("Baseline features:", X_train.shape[1])
print("Reduced features:", X_train_reduced.shape[1])

print("Baseline test accuracy:", accuracy)
print("Reduced test accuracy:", reduced_accuracy)

print("Baseline CV accuracy:", cv_scores.mean())
print("Reduced CV accuracy:", reduced_cv_scores.mean())


# --------------------------------------------------
# 19. SAVE REDUCED MODEL AND ARTIFACTS
# --------------------------------------------------

print("\n--- SAVING REDUCED MODEL ---")

MODEL_PATH.parent.mkdir(
    parents=True,
    exist_ok=True
)

# Store the exact selected feature order
feature_names = list(X_train_reduced.columns)

# Store training medians for future missing-value handling
feature_medians = X_train_reduced.median().to_dict()

# Store reduced model feature importance
reduced_feature_importance = dict(
    zip(
        feature_names,
        reduced_model.feature_importances_
    )
)

artifacts = {
    "model": reduced_model,
    "scaler": reduced_scaler,
    "feature_names": feature_names,
    "feature_medians": feature_medians,
    "feature_importance": reduced_feature_importance,
    "accuracy": float(reduced_accuracy),
    "confusion_matrix": reduced_cm.tolist(),
    "classification_report": reduced_report,
    "cv_scores": reduced_cv_scores.tolist(),
    "cv_mean_accuracy": float(reduced_cv_scores.mean()),
    "original_feature_count": int(X_train.shape[1]),
    "reduced_feature_count": len(feature_names),
    "correlation_threshold": 0.90
}

joblib.dump(artifacts, MODEL_PATH)

print("\nReduced model saved successfully!")
print("Saved location:", MODEL_PATH)
print("Saved model features:", len(feature_names))
print("Saved scaler features:", reduced_scaler.n_features_in_)


# --------------------------------------------------
# 20. FINAL SUMMARY
# --------------------------------------------------

print("\n========== FINAL PROJECT SUMMARY ==========")

print("Original features:", X_train.shape[1])
print("Reduced features:", len(feature_names))

print("Baseline accuracy:", accuracy)
print("Reduced accuracy:", reduced_accuracy)

print("Baseline CV accuracy:", cv_scores.mean())
print("Reduced CV accuracy:", reduced_cv_scores.mean())

print("\nModel training and evaluation completed successfully!")
