"""
Train the baseline Random Forest and save it to models/ids_model.joblib
so the Streamlit dashboard can load it instantly.

Run from anywhere:
    python src/save_model.py
"""

import time

from utils import MODEL_PATH, load_clean_data, train_and_save

if __name__ == "__main__":
    print("=" * 60)
    print("TRAINING AND SAVING MODEL")
    print("=" * 60)

    start = time.time()

    print("\nLoading cleaned dataset...")
    df = load_clean_data()
    print(f"Shape: {df.shape}")

    print("\nTraining Random Forest...")
    artifacts = train_and_save(df)

    print(f"\nTest accuracy : {artifacts['accuracy']:.4f}")
    print(f"DDoS recall   : {artifacts['report']['DDoS']['recall']:.4f}")
    print(f"Saved to      : {MODEL_PATH}")
    print(f"Done in {time.time() - start:.1f}s")
