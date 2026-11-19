
import streamlit as st
import pandas as pd
import plotly.express as px
import subprocess
import sys
import joblib
from pathlib import Path

# =====================================================
# PATH CONFIGURATION
# =====================================================

ROOT = Path(__file__).resolve().parent.parent

RESULTS_PATH = ROOT / "data" / "processed" / "live_predictions.csv"
HISTORY_PATH = ROOT / "data" / "processed" / "detection_history.csv"
MODEL_PATH = ROOT / "models" / "ids_model_42.joblib"
CAPTURE_SCRIPT = ROOT / "src" / "capture_and_predict.py"


# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="NIDS AI | Network Defense",
    page_icon="🛜",
    layout="wide"
)


# =====================================================
# CUSTOM CSS
# =====================================================

st.markdown("""
<style>
.stApp {
    background: #0B1118;
    color: #E8F0F7;
}

[data-testid="stSidebar"] {
    background: #101B26;
}

.block-container {
    padding-top: 2rem;
    max-width: 1450px;
}

.metric-card {
    background: #142331;
    border: 1px solid #263B4D;
    border-radius: 12px;
    padding: 20px;
}

.metric-label {
    color: #91A7B8;
    font-size: 13px;
}

.metric-value {
    font-size: 32px;
    font-weight: 700;
    margin-top: 8px;
}

.status {
    background: #12372E;
    color: #48E0AC;
    padding: 8px 14px;
    border-radius: 20px;
    font-weight: bold;
}

.monitor-panel {
    background: linear-gradient(135deg, #142938, #10202C);
    border: 1px solid #285064;
    border-radius: 14px;
    padding: 24px;
    margin-bottom: 20px;
}

.monitor-label {
    color: #8EA9B9;
    font-size: 12px;
    letter-spacing: 2px;
}

.monitor-title {
    color: #E8F5FC;
    font-size: 25px;
    font-weight: 700;
    margin-top: 8px;
}

.monitor-subtitle {
    color: #9CB2C0;
    font-size: 13px;
    margin-top: 8px;
}

.monitor-status {
    color: #45DEAA;
    font-weight: 700;
    font-size: 13px;
}

h1, h2, h3 {
    color: #E8F0F7 !important;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# REUSABLE FUNCTIONS
# =====================================================

def metric_card(label, value, color="#E8F0F7"):

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value" style="color:{color}">{value}</div>
    </div>
    """, unsafe_allow_html=True)


def load_predictions():

    if RESULTS_PATH.exists():

        try:
            return pd.read_csv(RESULTS_PATH)

        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            st.warning("Prediction file could not be read.")

    return pd.DataFrame(columns=[
        "src_ip",
        "dst_ip",
        "src_port",
        "dst_port",
        "Prediction"
    ])


def load_history():

    if HISTORY_PATH.exists():

        try:
            return pd.read_csv(HISTORY_PATH)

        except (pd.errors.EmptyDataError, pd.errors.ParserError):
            st.warning("Detection history file could not be read.")

    return pd.DataFrame(columns=[
        "capture_time",
        "total_flows",
        "ddos_detected",
        "benign_flows"
    ])


# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown("## NIDS AI 🛜")
st.sidebar.caption("NETWORK INTRUSION DETECTION")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Security Overview",
        "Live Detection",
        "Model Performance",
        "Dataset Testing"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("**SYSTEM STATUS**")

if MODEL_PATH.exists():

    st.sidebar.markdown(
        '<span class="status">● MODEL READY</span>',
        unsafe_allow_html=True
    )

else:

    st.sidebar.error("MODEL NOT FOUND")


# =====================================================
# MAIN HEADER
# =====================================================

st.title("NIDS AI 🛜")
st.caption("MACHINE LEARNING-BASED NETWORK INTRUSION DETECTION")


# =====================================================
# LOAD LATEST RESULTS
# =====================================================

results = load_predictions()

total = len(results)

ddos = (
    int((results["Prediction"] == "DDoS").sum())
    if total else 0
)

benign = (
    int((results["Prediction"] == "BENIGN").sum())
    if total else 0
)


# =====================================================
# PAGE 1: SECURITY OVERVIEW
# =====================================================

if page == "Security Overview":

    st.subheader("Security Overview")

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card("TOTAL NETWORK FLOWS", total)

    with c2:
        metric_card("DDoS ALERTS", ddos, "#FF6577")

    with c3:
        metric_card("BENIGN FLOWS", benign, "#48E0AC")

    st.write("")

    left, right = st.columns([1, 1])

    with left:

        st.markdown("### Network Security Status")

        if ddos:

            st.error(f"{ddos} suspicious flow(s) detected.")

        elif total > 0:

            st.success(
                "No DDoS predictions in the latest capture."
            )

        else:

            st.info("No prediction data available.")

        st.caption(
            "Status is based on the latest prediction file, "
            "not continuous network monitoring."
        )

    with right:

        st.markdown("### Traffic Distribution")

        if total:

            chart = pd.DataFrame({
                "Traffic": ["BENIGN", "DDoS"],
                "Flows": [benign, ddos]
            })

            fig = px.pie(
                chart,
                names="Traffic",
                values="Flows",
                hole=0.65,
                color="Traffic",
                color_discrete_map={
                    "BENIGN": "#48E0AC",
                    "DDoS": "#FF6577"
                }
            )

            fig.update_layout(
                paper_bgcolor="#0B1118",
                plot_bgcolor="#0B1118",
                font_color="#E8F0F7",
                margin=dict(t=20, b=20)
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info("No prediction data available yet.")

    # RECENT NETWORK ACTIVITY

    st.divider()

    st.markdown("### Recent Network Activity")

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    # DETECTION HISTORY

    st.divider()

    st.markdown("## Detection History")

    st.caption(
        "Historical records of previous network traffic scans"
    )

    history = load_history()

    if not history.empty:

        history["capture_time"] = pd.to_datetime(
            history["capture_time"],
            errors="coerce"
        )

        history = history.dropna(
            subset=["capture_time"]
        )

        if not history.empty:

            history = history.sort_values(
                "capture_time"
            )

            latest = history.iloc[-1]

            st.markdown("### Latest Scan")

            st.write(
                "Last capture: "
                + latest["capture_time"].strftime(
                    "%d %b %Y, %I:%M:%S %p"
                )
            )

            h1, h2, h3 = st.columns(3)

            with h1:

                st.metric(
                    "LATEST TOTAL FLOWS",
                    int(latest["total_flows"])
                )

            with h2:

                st.metric(
                    "LATEST DDoS ALERTS",
                    int(latest["ddos_detected"])
                )

            with h3:

                st.metric(
                    "LATEST BENIGN FLOWS",
                    int(latest["benign_flows"])
                )

            st.markdown("### Traffic Detection Trend")

            chart_data = history.set_index(
                "capture_time"
            )[[
                "ddos_detected",
                "benign_flows"
            ]]

            st.line_chart(chart_data)

            st.markdown("### Previous Scan Records")

            display_history = history.sort_values(
                "capture_time",
                ascending=False
            ).copy()

            display_history["capture_time"] = (
                display_history["capture_time"].dt.strftime(
                    "%d-%m-%Y %I:%M:%S %p"
                )
            )

            st.dataframe(
                display_history,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info("No valid detection history records found.")

    else:

        st.info(
            "Detection history will appear after your first scan."
        )


# =====================================================
# PAGE 2: LIVE DETECTION
# =====================================================

elif page == "Live Detection":

    st.markdown("## ◈ Live Traffic Intelligence")

    st.caption(
        "NETWORK FLOW ANALYSIS / RANDOM FOREST CLASSIFICATION"
    )

    st.markdown("""
    <div class="monitor-panel">
        <div class="monitor-label">DETECTION ENGINE</div>
        <div class="monitor-title">Network Threat Analysis</div>
        <div class="monitor-subtitle">
            Analyse extracted network flows using the trained
            42-feature Random Forest model.
        </div>
        <br>
        <div class="monitor-status">● MODEL AVAILABLE</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("### Analysis Controls")

    left, right = st.columns([2, 1])

    with left:

        st.markdown("**Run fresh network traffic analysis**")

        st.caption(
            "Captures packets from your Mac, extracts network flows "
            "and runs the trained Random Forest classifier."
        )

        if st.button(
            "▶ EXECUTE THREAT ANALYSIS",
            type="primary",
            use_container_width=True
        ):

            with st.spinner(
                "Capturing traffic and running DDoS detection..."
            ):

                try:

                    process = subprocess.run(
                        [
                            sys.executable,
                            str(CAPTURE_SCRIPT)
                        ],
                        cwd=ROOT,
                        capture_output=True,
                        text=True,
                        timeout=240
                    )

                    if process.returncode == 0:

                        st.success(
                            "Capture and analysis completed successfully."
                        )

                        if process.stdout:
                            st.code(process.stdout)

                        st.rerun()

                    else:

                        st.error("Analysis failed.")

                        if process.stderr:
                            st.code(process.stderr)

                        if process.stdout:
                            st.markdown("**Process output:**")
                            st.code(process.stdout)

                except subprocess.TimeoutExpired:

                    st.error(
                        "Analysis timed out. Try again."
                    )

                except Exception as error:

                    st.error(
                        f"Unexpected error: {error}"
                    )

    # REFRESH RESULTS

    results = load_predictions()

    total = len(results)

    ddos = (
        int((results["Prediction"] == "DDoS").sum())
        if total else 0
    )

    benign = (
        int((results["Prediction"] == "BENIGN").sum())
        if total else 0
    )

    with right:

        st.markdown("**Detection Summary**")

        st.metric("Flows Analysed", total)

        st.metric(
            "DDoS Predictions",
            ddos,
            delta_color="inverse"
        )

        st.metric(
            "Benign Predictions",
            benign
        )

    st.divider()

    # THREAT ASSESSMENT

    st.markdown("### Threat Assessment")

    if ddos > 0:

        st.error(
            f"⚠️ {ddos} flow(s) classified as DDoS."
        )

    elif total > 0:

        st.success(
            "No DDoS predictions in the latest available results."
        )

    else:

        st.info(
            "Run an analysis to generate prediction results."
        )

    st.caption(
        "Predictions are experimental and do not establish "
        "confirmed real-world attacks."
    )

    # FLOW INVESTIGATION

    st.markdown("### Flow Investigation")

    if total > 0:

        filter_type = st.selectbox(
            "Filter traffic",
            [
                "All flows",
                "DDoS only",
                "BENIGN only"
            ]
        )

        filtered = results.copy()

        if filter_type == "DDoS only":

            filtered = filtered[
                filtered["Prediction"] == "DDoS"
            ]

        elif filter_type == "BENIGN only":

            filtered = filtered[
                filtered["Prediction"] == "BENIGN"
            ]

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No prediction results available."
        )

    # LIVE DETECTION HISTORY

    st.divider()

    st.markdown("### Recent Detection History")

    history = load_history()

    if not history.empty:

        st.dataframe(
            history.tail(10).iloc[::-1],
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info("No previous scans available.")


# =====================================================
# PAGE 3: MODEL PERFORMANCE
# =====================================================

elif page == "Model Performance":

    st.subheader("Random Forest Model Performance")

    if MODEL_PATH.exists():

        artifact = joblib.load(MODEL_PATH)

        c1, c2 = st.columns(2)

        with c1:

            metric_card(
                "TEST ACCURACY",
                f"{artifact['accuracy']:.4%}",
                "#48E0AC"
            )

        with c2:

            metric_card(
                "SELECTED FEATURES",
                artifact["reduced_feature_count"]
            )

        st.divider()

        # CONFUSION MATRIX

        st.markdown("### Confusion Matrix")

        cm = pd.DataFrame(
            artifact["confusion_matrix"],
            index=[
                "Actual BENIGN",
                "Actual DDoS"
            ],
            columns=[
                "Predicted BENIGN",
                "Predicted DDoS"
            ]
        )

        st.dataframe(
            cm,
            use_container_width=True
        )

        # FEATURE IMPORTANCE

        st.markdown("### Feature Importance")

        importance = artifact.get(
            "feature_importance"
        )

        if importance:

            importance_df = pd.DataFrame(
                list(importance.items()),
                columns=[
                    "Feature",
                    "Importance"
                ]
            )

            importance_df = importance_df.sort_values(
                "Importance",
                ascending=False
            ).head(15)

            fig = px.bar(
                importance_df.sort_values(
                    "Importance",
                    ascending=True
                ),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Top 15 Important Features"
            )

            fig.update_layout(
                paper_bgcolor="#0B1118",
                plot_bgcolor="#0B1118",
                font_color="#E8F0F7"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

        else:

            st.info("Feature importance data is unavailable.")

        st.caption(
            "Performance measured on the held-out test dataset. "
            "This is not live detection accuracy."
        )

    else:

        st.error("Trained model not found.")


# =====================================================
# PAGE 4: DATASET TESTING
# =====================================================

elif page == "Dataset Testing":

    st.subheader("CSV Dataset Testing")

    st.caption(
        "Upload network traffic records and let the trained "
        "Random Forest model classify them."
    )

    st.markdown("""
    <div class="monitor-panel">
        <div class="monitor-label">OFFLINE DATASET ANALYSIS</div>
        <div class="monitor-title">DDoS Dataset Analyzer</div>
        <div class="monitor-subtitle">
            The model receives network traffic features only.
            It independently predicts BENIGN or DDoS.
            Actual labels are not used during prediction.
        </div>
        <br>
        <div class="monitor-status">● 42-FEATURE RANDOM FOREST MODEL</div>
    </div>
    """, unsafe_allow_html=True)

    if not MODEL_PATH.exists():

        st.error("Trained model not found.")

    else:

        uploaded_file = st.file_uploader(
            "Upload network traffic CSV",
            type=["csv"],
            help="Upload a CICIDS2017-style network traffic CSV."
        )

        if uploaded_file is not None:

            try:

                # LOAD CSV

                df = pd.read_csv(
                    uploaded_file,
                    low_memory=False
                )

                # NORMALIZE COLUMN NAMES

                df.columns = (
                    df.columns.astype(str)
                    .str.replace("\ufeff", "", regex=False)
                    .str.strip()
                )

                if df.columns.duplicated().any():

                    st.error(
                        "Duplicate column names found after cleaning headers."
                    )
                    st.stop()

                if df.empty:

                    st.error("The uploaded CSV contains no records.")
                    st.stop()

                # REMOVE ACTUAL LABEL COLUMN
                # IT WILL NOT BE USED FOR PREDICTION

                if "Label" in df.columns:

                    df = df.drop(
                        columns=["Label"]
                    )

                st.success("CSV uploaded successfully.")

                st.markdown("### Dataset Information")

                c1, c2, c3 = st.columns(3)

                with c1:

                    st.metric(
                        "TOTAL RECORDS",
                        f"{len(df):,}"
                    )

                with c2:

                    st.metric(
                        "TOTAL COLUMNS",
                        len(df.columns)
                    )

                with c3:

                    st.metric(
                        "MODEL FEATURES",
                        "42"
                    )

                st.info(
                    "The actual Label column is ignored and removed. "
                    "Only network traffic features are passed to the model."
                )

                st.divider()

                st.markdown("### Run DDoS Detection")

                if st.button(
                    "▶ RUN DDoS DETECTION",
                    type="primary",
                    use_container_width=True
                ):

                    with st.spinner(
                        "Loading model and analysing network traffic..."
                    ):

                        # LOAD SAVED MODEL ARTIFACT

                        artifact = joblib.load(MODEL_PATH)

                        model = artifact["model"]
                        scaler = artifact["scaler"]

                        feature_names = artifact["feature_names"]
                        feature_medians = artifact["feature_medians"]

                        # CHECK REQUIRED FEATURES

                        missing_features = [
                            feature
                            for feature in feature_names
                            if feature not in df.columns
                        ]

                        if missing_features:

                            st.error(
                                f"{len(missing_features)} required "
                                "model features are missing:"
                            )

                            st.write(missing_features)

                            st.stop()

                        # SELECT EXACT 42 FEATURES IN MODEL ORDER

                        X = df[feature_names].copy()

                        # CONVERT FEATURES TO NUMERIC

                        for column in feature_names:

                            X[column] = pd.to_numeric(
                                X[column],
                                errors="coerce"
                            )

                        # HANDLE INFINITE VALUES

                        X = X.replace(
                            [float("inf"), float("-inf")],
                            float("nan")
                        )

                        # IMPUTE MISSING VALUES USING TRAINING MEDIANS

                        medians = pd.Series(
                            feature_medians
                        ).reindex(feature_names)

                        X = X.fillna(medians)

                        if X.isna().any().any():

                            st.error(
                                "Some feature values could not be prepared. "
                                "Check the CSV and saved training medians."
                            )

                            st.stop()

                        # APPLY SAVED SCALER

                        X_scaled = scaler.transform(X)

                        # MODEL PREDICTION

                        predictions = model.predict(X_scaled)

                        # CONVERT NUMERIC PREDICTIONS TO LABELS

                        predicted_labels = [
                            "DDoS" if prediction == 1 else "BENIGN"
                            for prediction in predictions
                        ]

                        # CREATE OUTPUT DATAFRAME
                        # ORIGINAL LABEL COLUMN IS NOT INCLUDED

                        results_df = df.copy()

                        results_df["Predicted Label"] = predicted_labels

                        # COUNT PREDICTIONS

                        total_records = len(results_df)

                        ddos_count = predicted_labels.count("DDoS")

                        benign_count = predicted_labels.count("BENIGN")

                        # SAVE RESULTS IN STREAMLIT SESSION

                        st.session_state["dataset_results"] = results_df

                        st.session_state["dataset_summary"] = {
                            "total": total_records,
                            "ddos": ddos_count,
                            "benign": benign_count
                        }

                # DISPLAY RESULTS

                if "dataset_results" in st.session_state:

                    results_df = st.session_state["dataset_results"]

                    summary = st.session_state["dataset_summary"]

                    st.divider()

                    st.markdown("## Detection Results")

                    a, b, c = st.columns(3)

                    with a:

                        metric_card(
                            "TOTAL RECORDS",
                            f"{summary['total']:,}"
                        )

                    with b:

                        metric_card(
                            "PREDICTED DDoS",
                            f"{summary['ddos']:,}",
                            "#FF6577"
                        )

                    with c:

                        metric_card(
                            "PREDICTED BENIGN",
                            f"{summary['benign']:,}",
                            "#48E0AC"
                        )

                    # PREDICTION DISTRIBUTION

                    st.markdown("### Predicted Traffic Distribution")

                    prediction_chart = pd.DataFrame({
                        "Traffic": ["BENIGN", "DDoS"],
                        "Records": [
                            summary["benign"],
                            summary["ddos"]
                        ]
                    })

                    fig = px.pie(
                        prediction_chart,
                        names="Traffic",
                        values="Records",
                        hole=0.6,
                        color="Traffic",
                        color_discrete_map={
                            "BENIGN": "#48E0AC",
                            "DDoS": "#FF6577"
                        }
                    )

                    fig.update_layout(
                        paper_bgcolor="#0B1118",
                        plot_bgcolor="#0B1118",
                        font_color="#E8F0F7"
                    )

                    st.plotly_chart(
                        fig,
                        use_container_width=True
                    )

                    # PREDICTION FILTER

                    st.markdown("### Filter Predictions")

                    filter_type = st.selectbox(
                        "Select traffic type",
                        [
                            "All predictions",
                            "DDoS only",
                            "BENIGN only"
                        ],
                        key="dataset_prediction_filter"
                    )

                    filtered_results = results_df.copy()

                    if filter_type == "DDoS only":

                        filtered_results = filtered_results[
                            filtered_results["Predicted Label"] == "DDoS"
                        ]

                    elif filter_type == "BENIGN only":

                        filtered_results = filtered_results[
                            filtered_results["Predicted Label"] == "BENIGN"
                        ]

                    st.dataframe(
                        filtered_results,
                        use_container_width=True,
                        hide_index=True
                    )

                    # DOWNLOAD RESULTS

                    st.divider()

                    st.markdown("### Download Results")

                    csv_data = results_df.to_csv(
                        index=False
                    ).encode("utf-8")

                    st.download_button(
                        label="⬇ DOWNLOAD PREDICTION RESULTS",
                        data=csv_data,
                        file_name="ddos_dataset_predictions.csv",
                        mime="text/csv",
                        use_container_width=True
                    )

                    st.caption(
                        "The downloaded CSV contains the network features "
                        "and the model's Predicted Label. The original "
                        "Label column is not included."
                    )

            except Exception as error:

                st.error(
                    f"Dataset analysis failed: {error}"
                )

        else:

            st.info(
                "Upload a CSV file to begin dataset testing."
            )
