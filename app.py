import json
import os

import joblib
import pandas as pd
import streamlit as st

from train_model import DATA_PATH, METRICS_PATH, MODEL_PATH, RISK_ORDER, train

st.set_page_config(page_title="Server Failure Risk Predictor", page_icon="🖥️", layout="wide")

ICONS = {"Low": "🟢", "Medium": "🟠", "High": "🔴"}
FEATURES = {
    "cpu_usage_percent": ("CPU usage (%)", 0.0, 100.0, 55.0),
    "ram_usage_percent": ("RAM usage (%)", 0.0, 100.0, 56.0),
    "disk_usage_percent": ("Disk usage (%)", 0.0, 100.0, 50.0),
    "network_usage_percent": ("Network usage (%)", 0.0, 100.0, 43.0),
    "active_jobs": ("Active jobs", 0, 30, 6),
    "idle_time_minutes": ("Idle time (minutes)", 0, 600, 279),
    "power_consumption_watts": ("Power consumption (W)", 0, 600, 300),
    "temperature_celsius": ("Temperature (°C)", 0.0, 120.0, 58.0),
}


@st.cache_resource(show_spinner="Loading model (first run may take a minute)...")
def load_model():
    """Load the saved model; train it again if it is missing or incompatible."""
    try:
        if os.path.exists(MODEL_PATH) and os.path.exists(METRICS_PATH):
            with open(METRICS_PATH) as f:
                return joblib.load(MODEL_PATH), json.load(f)
    except Exception:
        pass
    return train(verbose=False)


@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)


model, metrics = load_model()
df = load_data()

st.sidebar.title("🖥️ Server Risk")
page = st.sidebar.radio("Go to", ["Predict", "Data Explorer", "Model Performance"])
st.sidebar.caption(f"Model: {metrics['best_model']}")

# ---------------------------------------------------------------- Predict
if page == "Predict":
    st.title("Server Failure Risk Prediction")
    st.write("Enter the live monitoring metrics of a server to predict its failure risk.")

    values = {}
    cols = st.columns(2)
    for i, (key, (label, lo, hi, default)) in enumerate(FEATURES.items()):
        with cols[i % 2]:
            values[key] = st.slider(label, lo, hi, default)

    if st.button("Predict risk", type="primary"):
        row = pd.DataFrame([values])[metrics["features"]]
        pred = int(model.predict(row)[0])
        proba = model.predict_proba(row)[0]
        label = RISK_ORDER[pred]

        msg = f"{ICONS[label]} Predicted failure risk: **{label}**"
        if label == "High":
            st.error(msg + " — inspect this server soon.")
        elif label == "Medium":
            st.warning(msg + " — keep an eye on it.")
        else:
            st.success(msg + " — server looks healthy.")

        st.subheader("Probability of each class")
        prob_df = pd.DataFrame({"Risk": RISK_ORDER, "Probability": proba}).set_index("Risk")
        st.bar_chart(prob_df)
        st.dataframe(prob_df.style.format("{:.1%}"), use_container_width=True)

# ---------------------------------------------------------- Data Explorer
elif page == "Data Explorer":
    st.title("Data Explorer")
    c1, c2, c3 = st.columns(3)
    c1.metric("Records", f"{len(df):,}")
    c2.metric("Servers", df["node_id"].nunique())
    c3.metric("Features", len(metrics["features"]))

    st.subheader("Dataset preview")
    st.dataframe(df.head(100), use_container_width=True)

    st.subheader("Failure risk distribution")
    counts = df["failure_risk"].value_counts().reindex(RISK_ORDER)
    st.bar_chart(counts)

    st.subheader("Average metrics by risk level")
    avg = df.groupby("failure_risk")[metrics["features"]].mean().reindex(RISK_ORDER).round(2)
    st.dataframe(avg, use_container_width=True)

    st.subheader("Compare a feature across risk levels")
    feat = st.selectbox("Feature", metrics["features"])
    st.bar_chart(avg[feat])

# ------------------------------------------------------ Model Performance
else:
    st.title("Model Performance")
    st.write(f"Best model (by cross-validated F1): **{metrics['best_model']}**")

    c1, c2 = st.columns(2)
    c1.metric("Train accuracy", f"{metrics['train_accuracy']:.2%}")
    c2.metric("Test accuracy (unseen servers)", f"{metrics['test_accuracy']:.2%}")

    st.subheader("Model comparison (5-fold cross-validation)")
    st.dataframe(pd.DataFrame(metrics["cv_results"]).set_index("Model"), use_container_width=True)

    st.subheader("Classification report (test data)")
    rep = pd.DataFrame(metrics["report"]).T.loc[RISK_ORDER, ["precision", "recall", "f1-score", "support"]]
    st.dataframe(rep.round(3), use_container_width=True)

    st.subheader("Confusion matrix (rows = actual, columns = predicted)")
    cm = pd.DataFrame(metrics["confusion_matrix"],
                      index=[f"Actual {r}" for r in RISK_ORDER],
                      columns=[f"Pred {r}" for r in RISK_ORDER])
    st.dataframe(cm, use_container_width=True)

    st.subheader("Feature importance")
    imp = pd.Series(metrics["feature_importance"]).sort_values()
    st.bar_chart(imp)
