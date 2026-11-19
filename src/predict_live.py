import pandas as pd
import joblib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MODEL_PATH = ROOT / "models" / "ids_model_42.joblib"
FLOW_PATH = ROOT / "data" / "processed" / "browsing_flows.csv"

artifacts = joblib.load(MODEL_PATH)

model = artifacts["model"]
scaler = artifacts["scaler"]
features = artifacts["feature_names"]

flows = pd.read_csv(FLOW_PATH)

# Map CICFlowMeter output columns to model columns
column_mapping = {
    "Destination Port": "dst_port",
    "Flow Duration": "flow_duration",
    "Total Fwd Packets": "tot_fwd_pkts",
    "Total Length of Fwd Packets": "totlen_fwd_pkts",
    "Fwd Packet Length Max": "fwd_pkt_len_max",
    "Fwd Packet Length Min": "fwd_pkt_len_min",
    "Bwd Packet Length Max": "bwd_pkt_len_max",
    "Bwd Packet Length Min": "bwd_pkt_len_min",
    "Flow Bytes/s": "flow_byts_s",
    "Flow Packets/s": "flow_pkts_s",
    "Flow IAT Mean": "flow_iat_mean",
    "Flow IAT Min": "flow_iat_min",
    "Fwd IAT Min": "fwd_iat_min",
    "Bwd IAT Total": "bwd_iat_tot",
    "Bwd IAT Mean": "bwd_iat_mean",
    "Bwd IAT Std": "bwd_iat_std",
    "Fwd PSH Flags": "fwd_psh_flags",
    "Bwd PSH Flags": "bwd_psh_flags",
    "Fwd URG Flags": "fwd_urg_flags",
    "Bwd URG Flags": "bwd_urg_flags",
    "Bwd Packets/s": "bwd_pkts_s",
    "Min Packet Length": "pkt_len_min",
    "Max Packet Length": "pkt_len_max",
    "FIN Flag Count": "fin_flag_cnt",
    "RST Flag Count": "rst_flag_cnt",
    "PSH Flag Count": "psh_flag_cnt",
    "ACK Flag Count": "ack_flag_cnt",
    "URG Flag Count": "urg_flag_cnt",
    "CWE Flag Count": None,
    "Down/Up Ratio": "down_up_ratio",
    "Fwd Avg Bytes/Bulk": "fwd_byts_b_avg",
    "Fwd Avg Packets/Bulk": "fwd_pkts_b_avg",
    "Fwd Avg Bulk Rate": "fwd_blk_rate_avg",
    "Bwd Avg Bytes/Bulk": "bwd_byts_b_avg",
    "Bwd Avg Packets/Bulk": "bwd_pkts_b_avg",
    "Bwd Avg Bulk Rate": "bwd_blk_rate_avg",
    "Init_Win_bytes_forward": "init_fwd_win_byts",
    "Init_Win_bytes_backward": "init_bwd_win_byts",
    "min_seg_size_forward": "fwd_seg_size_min",
    "Active Mean": "active_mean",
    "Active Std": "active_std",
    "Idle Std": "idle_std",
}

X = pd.DataFrame(index=flows.index)

for feature in features:
    source = column_mapping.get(feature)

    if source is None:
        X[feature] = 0
    elif source in flows.columns:
        X[feature] = flows[source]
    else:
        raise ValueError(f"Missing feature: {source}")

# Convert time features from seconds to microseconds
time_features = [
    "Flow Duration",
    "Flow IAT Mean",
    "Flow IAT Min",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
]

for feature in time_features:
    if feature in X.columns:
        X[feature] *= 1_000_000

X = X.replace([float("inf"), -float("inf")], 0).fillna(0)

X = X[features]

X_scaled = scaler.transform(X)
predictions = model.predict(X_scaled)

results = flows[["src_ip", "dst_ip", "src_port", "dst_port"]].copy()
results["Prediction"] = [
    "DDoS" if prediction == 1 else "BENIGN"
    for prediction in predictions
]
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_PATH = BASE_DIR / "data" / "processed" / "live_predictions.csv"

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
results.to_csv(OUTPUT_PATH, index=False)

print(f"\nPredictions saved to: {OUTPUT_PATH}")

print("\nLIVE TRAFFIC PREDICTIONS")
print(results.to_string(index=False))
print("\nTotal flows:", len(results))
print("Predicted DDoS:", sum(predictions == 1))
print("Predicted BENIGN:", sum(predictions == 0))
print("\nNOTE: Experimental predictions; not yet validated for live deployment.")