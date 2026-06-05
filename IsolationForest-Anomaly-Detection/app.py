import streamlit as st
import pandas as pd
import pickle

from sklearn.decomposition import PCA
import plotly.express as px

st.set_page_config(
    page_title="Credit Card Fraud Detection",
    layout="wide"
)

# Load Data
df = pd.read_csv("data/creditcard.csv")

# Load Model
with open(
    "models/isolation_forest.pkl",
    "rb"
) as f:

    model, scaler = pickle.load(f)

# Sidebar
page = st.sidebar.radio(
    "Navigation",
    [
        "Dataset Overview",
        "Fraud Detection",
        "Transaction Analysis"
    ]
)

# ======================================
# DATASET OVERVIEW
# ======================================

if page == "Dataset Overview":

    st.title("💳 Credit Card Fraud Dataset")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Total Transactions",
            len(df)
        )

    with col2:
        st.metric(
            "Fraud Cases",
            df["Class"].sum()
        )

    st.dataframe(df.head())

    st.subheader("Class Distribution")

    st.bar_chart(
        df["Class"].value_counts()
    )

# ======================================
# FRAUD DETECTION
# ======================================

elif page == "Fraud Detection":

    st.title("🚨 Isolation Forest Fraud Detection")

    contamination = st.slider(
        "Contamination",
        0.001,
        0.02,
        0.002,
        0.001
    )

    X = df.drop(
        "Class",
        axis=1
    )

    X_scaled = scaler.transform(X)

    model.set_params(
        contamination=contamination
    )

    predictions = model.fit_predict(
        X_scaled
    )

    results = df.copy()

    results["Prediction"] = predictions

    results["Status"] = results[
        "Prediction"
    ].map(
        {
            1: "Normal",
            -1: "Fraud"
        }
    )

    st.subheader("Detection Results")

    st.dataframe(
        results.head()
    )

    frauds = results[
        results["Prediction"] == -1
    ]

    st.subheader(
        "Detected Fraud Transactions"
    )

    st.write(
        f"Detected Frauds: {len(frauds)}"
    )

    st.dataframe(
        frauds.head(20)
    )

    # Save Results

    results.to_csv(
        "outputs/anomaly_results.csv",
        index=False
    )

    # PCA Visualization

    sample = results.sample(
        5000,
        random_state=42
    )

    X_sample = sample.drop(
        ["Class", "Prediction", "Status"],
        axis=1
    )

    X_sample_scaled = scaler.transform(
        X_sample
    )

    pca = PCA(
        n_components=2
    )

    pca_result = pca.fit_transform(
        X_sample_scaled
    )

    plot_df = pd.DataFrame({
        "PC1": pca_result[:,0],
        "PC2": pca_result[:,1],
        "Status": sample["Status"]
    })

    fig = px.scatter(
        plot_df,
        x="PC1",
        y="PC2",
        color="Status",
        title="Fraud Detection Visualization"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# ======================================
# TRANSACTION ANALYSIS
# ======================================

elif page == "Transaction Analysis":

    st.title("🔍 Transaction Analysis")

    transaction_id = st.number_input(
        "Enter Transaction Index",
        min_value=0,
        max_value=len(df)-1,
        value=0
    )

    row = df.iloc[[transaction_id]]

    X = row.drop(
        "Class",
        axis=1
    )

    X_scaled = scaler.transform(X)

    prediction = model.predict(
        X_scaled
    )[0]

    actual = row["Class"].values[0]

    st.subheader("Transaction Details")

    st.dataframe(row)

    if prediction == -1:

        st.error(
            "Predicted: Fraudulent Transaction"
        )

    else:

        st.success(
            "Predicted: Normal Transaction"
        )

    st.info(
        f"Actual Class: {actual}"
    )