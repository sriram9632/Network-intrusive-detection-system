"""
Network Intrusion Detection - Streamlit dashboard

Run from the project root:
    streamlit run app/dashboard.py
"""

import sys
from pathlib import Path

# Make `src` importable no matter where streamlit is launched from
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.utils import (
    CLASS_NAMES,
    DATA_PATH,
    MODEL_PATH,
    load_artifacts,
    load_clean_data,
    prepare_features,
    predict_flows,
    train_and_save,
)

# --------------------------------------------------
# Page setup
# --------------------------------------------------

st.set_page_config(
    page_title="Network Intrusion Detection",
    page_icon="🛡️",
    layout="wide",
)

COLORS = {"BENIGN": "#2ecc71", "DDoS": "#e74c3c"}


# --------------------------------------------------
# Cached loaders
# --------------------------------------------------

@st.cache_data(show_spinner="Loading dataset...")
def get_data() -> pd.DataFrame:
    return load_clean_data()


@st.cache_resource(show_spinner="Loading model...")
def get_artifacts():
    return load_artifacts()


# Leading underscore = Streamlit won't hash the big dataframe on every rerun
@st.cache_data(show_spinner=False)
def get_plot_sample(_df: pd.DataFrame, n: int = 30000) -> pd.DataFrame:
    return _df.sample(min(n, len(_df)), random_state=42)


@st.cache_data(show_spinner=False)
def get_target_correlation(_df: pd.DataFrame, features: tuple) -> pd.Series:
    corr = _df[list(features)].corrwith(_df["Target"])
    return corr.dropna().abs().sort_values(ascending=False)


# --------------------------------------------------
# Pages
# --------------------------------------------------

def page_overview(df: pd.DataFrame, art: dict):
    st.title("🛡️ Network Intrusion Detection")
    st.caption("Machine learning + cybersecurity: detecting DDoS attacks in network flow data")

    counts = df["Label"].value_counts()
    total = len(df)
    ddos = int(counts.get("DDoS", 0))
    benign = int(counts.get("BENIGN", 0))

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total flows", f"{total:,}")
    c2.metric("Features", len(art["feature_names"]))
    c3.metric("DDoS flows", f"{ddos:,}", f"{ddos / total:.1%} of traffic", delta_color="off")
    c4.metric("Benign flows", f"{benign:,}", f"{benign / total:.1%} of traffic", delta_color="off")

    left, right = st.columns(2)
    with left:
        fig = px.pie(
            names=counts.index,
            values=counts.values,
            hole=0.5,
            color=counts.index,
            color_discrete_map=COLORS,
            title="Traffic composition",
        )
        fig.update_traces(textinfo="percent+label")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.bar(
            x=counts.index,
            y=counts.values,
            color=counts.index,
            color_discrete_map=COLORS,
            labels={"x": "Traffic type", "y": "Number of flows"},
            title="Flows per class",
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Sample of flows")
    st.dataframe(
        df.drop(columns=["Target"]).sample(200, random_state=1),
        use_container_width=True,
        height=300,
    )


def page_explorer(df: pd.DataFrame, art: dict):
    st.title("🔍 Traffic Explorer")
    st.caption("Compare how benign and DDoS traffic differ, feature by feature")

    features = art["feature_names"]
    importance = pd.Series(art["feature_importance"]).sort_values(ascending=False)

    col1, col2, col3 = st.columns([3, 1, 1])
    feature = col1.selectbox(
        "Feature",
        features,
        index=features.index(importance.index[0]),
        help="Defaults to the feature the model relies on most.",
    )
    log_y = col2.checkbox("Log y-axis", value=True)
    log_x = col3.checkbox("Log x-axis", value=False)

    sample = get_plot_sample(df)

    left, right = st.columns(2)
    with left:
        fig = px.histogram(
            sample,
            x=feature,
            color="Label",
            nbins=60,
            barmode="overlay",
            opacity=0.65,
            color_discrete_map=COLORS,
            log_y=log_y,
            title=f"Distribution of {feature}",
        )
        if log_x:
            fig.update_xaxes(type="log")
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.box(
            sample,
            x="Label",
            y=feature,
            color="Label",
            color_discrete_map=COLORS,
            title=f"{feature} by traffic type",
            log_y=log_x,
        )
        fig.update_layout(showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Summary statistics")
    st.dataframe(df.groupby("Label")[feature].describe().T, use_container_width=True)

    st.subheader("Features most correlated with attack traffic")
    top_n = st.slider("Number of features", 5, 30, 15, key="corr_n")
    corr = get_target_correlation(df, tuple(features)).head(top_n)
    fig = px.bar(
        x=corr.values,
        y=corr.index,
        orientation="h",
        labels={"x": "|correlation| with DDoS label", "y": ""},
    )
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, use_container_width=True)


def page_performance(art: dict):
    st.title("📈 Model Performance")
    st.caption(
        f"Random Forest (100 trees) evaluated on {art['n_test']:,} held-out flows "
        f"(trained on {art['n_train']:,})"
    )

    report = art["report"]
    ddos = report["DDoS"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{art['accuracy']:.4%}")
    c2.metric("DDoS precision", f"{ddos['precision']:.4f}")
    c3.metric("DDoS recall", f"{ddos['recall']:.4f}")
    c4.metric("DDoS F1-score", f"{ddos['f1-score']:.4f}")

    left, right = st.columns(2)
    with left:
        cm = np.array(art["confusion_matrix"])
        fig = px.imshow(
            cm,
            text_auto=True,
            x=[f"Predicted {c}" for c in CLASS_NAMES],
            y=[f"Actual {c}" for c in CLASS_NAMES],
            color_continuous_scale="Blues",
            title="Confusion matrix",
        )
        st.plotly_chart(fig, use_container_width=True)

        fn = int(cm[1][0])
        fp = int(cm[0][1])
        st.caption(
            f"Missed attacks (false negatives): **{fn}** · "
            f"False alarms (false positives): **{fp}**"
        )
    with right:
        st.markdown("**Classification report**")
        rows = CLASS_NAMES + ["macro avg", "weighted avg"]
        report_df = pd.DataFrame({r: report[r] for r in rows}).T
        report_df["support"] = report_df["support"].astype(int)
        st.dataframe(
            report_df.style.format(
                {"precision": "{:.4f}", "recall": "{:.4f}", "f1-score": "{:.4f}"}
            ),
            use_container_width=True,
        )
        st.info(
            "Scores this close to 100% are common on the CIC-IDS2017 DDoS data, "
            "because DDoS flows look very different from normal traffic. "
            "Expect lower numbers on harder attack types or other datasets."
        )

    st.subheader("Feature importance")
    importance = pd.Series(art["feature_importance"]).sort_values(ascending=False)
    top_n = st.slider("Number of features", 5, 30, 15, key="imp_n")
    top = importance.head(top_n)
    fig = px.bar(
        x=top.values,
        y=top.index,
        orientation="h",
        labels={"x": "Importance", "y": ""},
    )
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(fig, use_container_width=True)


def render_result(label: str, ddos_prob: float):
    """Banner + gauge for a single prediction."""
    left, right = st.columns([1, 1])
    with left:
        if label == "DDoS":
            st.error("⚠️ **DDoS ATTACK DETECTED**")
            st.markdown(
                "**Recommended action**\n"
                "- Generate a security alert\n"
                "- Apply rate limiting\n"
                "- Investigate source traffic\n"
                "- Consider temporary blocking"
            )
        else:
            st.success("✅ **BENIGN TRAFFIC**")
            st.markdown("Traffic appears normal.")
        confidence = ddos_prob if label == "DDoS" else 1 - ddos_prob
        st.metric("Confidence", f"{confidence:.2%}")
    with right:
        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=ddos_prob * 100,
                number={"suffix": "%"},
                title={"text": "DDoS probability"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#e74c3c" if ddos_prob >= 0.5 else "#2ecc71"},
                    "threshold": {"line": {"color": "black", "width": 3}, "value": 50},
                },
            )
        )
        fig.update_layout(height=260, margin=dict(t=60, b=10, l=30, r=30))
        st.plotly_chart(fig, use_container_width=True)


def tab_single_flow(df: pd.DataFrame, art: dict):
    st.markdown(
        "Pick a real flow from the **held-out test set** (flows the model never saw "
        "during training), then tweak its most important features to see how the "
        "prediction reacts."
    )

    try:
        test_df = df.loc[art["test_index"]]
    except KeyError:
        st.warning(
            "The saved model doesn't match the current dataset, so samples come "
            "from the full dataset. Re-run `python src/save_model.py` to refresh it."
        )
        test_df = df

    b1, b2, b3 = st.columns(3)
    if b1.button("🎲 Random flow", use_container_width=True):
        st.session_state["flow_idx"] = test_df.sample(1).index[0]
    if b2.button("🔴 Random DDoS flow", use_container_width=True):
        st.session_state["flow_idx"] = test_df[test_df["Label"] == "DDoS"].sample(1).index[0]
    if b3.button("🟢 Random benign flow", use_container_width=True):
        st.session_state["flow_idx"] = test_df[test_df["Label"] == "BENIGN"].sample(1).index[0]

    if "flow_idx" not in st.session_state or st.session_state["flow_idx"] not in test_df.index:
        st.session_state["flow_idx"] = test_df.index[0]

    idx = st.session_state["flow_idx"]
    row = test_df.loc[idx]
    st.caption(f"Flow #{idx} · true label: **{row['Label']}**")

    importance = pd.Series(art["feature_importance"]).sort_values(ascending=False)
    top_features = importance.head(6).index.tolist()

    with st.expander("Adjust the most influential features", expanded=False):
        cols = st.columns(3)
        overrides = {}
        for i, feat in enumerate(top_features):
            overrides[feat] = cols[i % 3].number_input(
                feat,
                value=float(row[feat]),
                format="%.2f",
                key=f"{feat}_{idx}",
            )

    flow = row[art["feature_names"]].to_dict()
    flow.update(overrides)

    X, _ = prepare_features(pd.DataFrame([flow]), art)
    pred, proba = predict_flows(art, X)
    label = CLASS_NAMES[int(pred[0])]

    render_result(label, float(proba[0]))


def tab_batch(df: pd.DataFrame, art: dict):
    st.markdown(
        "Upload a CSV of network flows (CIC-IDS2017 format) and every row will be "
        "classified. Column names are matched after trimming spaces."
    )

    uploaded = st.file_uploader("Flow data (.csv)", type="csv")
    use_demo = st.checkbox("No file handy? Use 5,000 random test-set flows as a demo")

    data = None
    if uploaded is not None:
        data = pd.read_csv(uploaded)
        data.columns = data.columns.str.strip()
    elif use_demo:
        try:
            data = df.loc[art["test_index"]].sample(5000, random_state=7).drop(columns=["Target"])
        except KeyError:
            data = df.sample(5000, random_state=7).drop(columns=["Target"])

    if data is None:
        return

    missing = [f for f in art["feature_names"] if f not in data.columns]
    if missing:
        st.error(
            f"The file is missing {len(missing)} required feature column(s), "
            f"for example: {', '.join(missing[:5])}"
        )
        return

    X, n_filled = prepare_features(data, art)
    pred, proba = predict_flows(art, X)

    results = data.copy()
    results["Prediction"] = [CLASS_NAMES[p] for p in pred]
    results["DDoS probability"] = proba

    flagged = int(pred.sum())
    total = len(results)

    c1, c2, c3 = st.columns(3)
    c1.metric("Flows analysed", f"{total:,}")
    c2.metric("Flagged as DDoS", f"{flagged:,}")
    c3.metric("Share flagged", f"{flagged / total:.1%}")

    if n_filled:
        st.caption(
            f"{n_filled:,} row(s) had missing or infinite values, "
            "which were replaced with training-set medians."
        )

    if flagged / total > 0.5:
        st.error("🚨 More than half of this traffic looks like a DDoS attack.")
    elif flagged:
        st.warning(f"⚠️ {flagged:,} suspicious flow(s) found.")
    else:
        st.success("✅ No attack traffic detected.")

    if "Label" in results.columns:
        accuracy = (results["Label"] == results["Prediction"]).mean()
        st.info(f"The file includes a `Label` column. Agreement with the model: **{accuracy:.2%}**")

    left, right = st.columns([1, 2])
    with left:
        pred_counts = results["Prediction"].value_counts()
        fig = px.pie(
            names=pred_counts.index,
            values=pred_counts.values,
            hole=0.5,
            color=pred_counts.index,
            color_discrete_map=COLORS,
            title="Predictions",
        )
        st.plotly_chart(fig, use_container_width=True)
    with right:
        fig = px.histogram(
            results,
            x="DDoS probability",
            nbins=40,
            log_y=True,
            title="Distribution of DDoS probability",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Flagged flows")
    flagged_df = results[results["Prediction"] == "DDoS"].sort_values(
        "DDoS probability", ascending=False
    )
    st.dataframe(flagged_df.head(500), use_container_width=True, height=300)

    st.download_button(
        "⬇️ Download all predictions (CSV)",
        data=results.to_csv(index=False).encode("utf-8"),
        file_name="ids_predictions.csv",
        mime="text/csv",
    )


def page_detection(df: pd.DataFrame, art: dict):
    st.title("🚨 Live Detection")
    tab1, tab2 = st.tabs(["Single flow", "Batch upload"])
    with tab1:
        tab_single_flow(df, art)
    with tab2:
        tab_batch(df, art)


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():
    st.sidebar.title("🛡️ IDS Dashboard")
    page = st.sidebar.radio(
        "Navigate",
        ["Overview", "Traffic Explorer", "Model Performance", "Live Detection"],
    )

    if not DATA_PATH.exists():
        st.error(
            f"Dataset not found at `{DATA_PATH}`. "
            "Run `python src/preprocessing.py` first to create it."
        )
        st.stop()

    df = get_data()
    art = get_artifacts()

    if art is None:
        st.title("🛡️ Network Intrusion Detection")
        st.warning(f"No trained model found at `{MODEL_PATH}`.")
        st.write(
            "Train it from the terminal with `python src/save_model.py`, "
            "or click below (takes roughly 30-60 seconds)."
        )
        if st.button("Train model now", type="primary"):
            with st.spinner("Training Random Forest..."):
                train_and_save(df)
            get_artifacts.clear()
            st.rerun()
        st.stop()

    st.sidebar.divider()
    st.sidebar.caption(f"Model accuracy: {art['accuracy']:.2%}")
    st.sidebar.caption(f"Dataset: {len(df):,} flows")

    if page == "Overview":
        page_overview(df, art)
    elif page == "Traffic Explorer":
        page_explorer(df, art)
    elif page == "Model Performance":
        page_performance(art)
    else:
        page_detection(df, art)


main()
