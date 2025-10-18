import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans

st.set_page_config(page_title="Mall Customers Clustering", layout="wide")

FEATURES_WITH_GENRE = ["Age", "Annual Income (k$)", "Spending Score (1-100)", "Genre_num"]
ART_SCALER = "scaler_with_genre.pkl"
ART_MODEL = "kmeans_with_genre.pkl"

def encode_genre(df):
    df = df.copy()
    if "Genre" not in df.columns:
        raise ValueError("Missing required column: Genre")
    df["Genre_num"] = df["Genre"].map({"Female": 0, "Male": 1})
    if df["Genre_num"].isnull().any():
        raise ValueError("Found unknown Genre values; expected Male/Female only.")
    return df

def preprocess_with_genre(df):
    df = encode_genre(df)
    missing = [c for c in ["Age", "Annual Income (k$)", "Spending Score (1-100)"] if c not in df.columns]
    if len(missing) > 0:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    X = df[FEATURES_WITH_GENRE].astype(float)
    return df, X

@st.cache_resource
def retrain_and_save(X):
    scaler_new = StandardScaler()
    X_scaled_new = scaler_new.fit_transform(X)

    kmeans_new = KMeans(n_clusters=5, random_state=42, n_init=10)
    kmeans_new.fit(X_scaled_new)

    joblib.dump(scaler_new, ART_SCALER)
    joblib.dump(kmeans_new, ART_MODEL)
    return scaler_new, kmeans_new

def load_or_retrain(X, force_retrain):
    if force_retrain:
        scaler, model = retrain_and_save(X)
        return scaler, model, "Artifacts retrained and saved."
    if os.path.exists(ART_SCALER) and os.path.exists(ART_MODEL):
        try:
            scaler = joblib.load(ART_SCALER)
            model = joblib.load(ART_MODEL)
            return scaler, model, "Loaded existing with-genre artifacts."
        except Exception:
            scaler, model = retrain_and_save(X)
            return scaler, model, "Existing artifacts failed to load; retrained."
    else:
        scaler, model = retrain_and_save(X)
        return scaler, model, "Artifacts not found; retrained."

st.title("Mall Customers Clustering")
st.caption("Features used: " + ", ".join(FEATURES_WITH_GENRE))

uploaded = st.file_uploader("Upload Mall_Customers.csv", type=["csv"])
force_retrain = st.checkbox(" Upload data", value=False)

if uploaded is not None:
    try:
        df_in = pd.read_csv(uploaded, encoding="ascii")
    except Exception:
        uploaded.seek(0)
        df_in = pd.read_csv(uploaded)

    st.subheader("Preview of uploaded data")
    st.dataframe(df_in.head())

    try:
        df_proc, X = preprocess_with_genre(df_in)
        scaler, model, status = load_or_retrain(X, force_retrain)
        st.info(status)

        X_scaled = scaler.transform(X)
        clusters = model.predict(X_scaled)
        df_proc["cluster"] = clusters

        st.subheader("Cluster assignments (head)")
        st.dataframe(df_proc.head())

        st.subheader("Cluster counts")
        counts = df_proc["cluster"].value_counts().sort_index()
        st.bar_chart(counts)

        st.subheader("Cluster-wise feature means")
        means = df_proc.groupby("cluster")[FEATURES_WITH_GENRE].mean().round(2)
        st.dataframe(means)

        csv_out = df_proc.to_csv(index=False)
        st.download_button("Download predictions as CSV", data=csv_out, file_name="mall_customers_with_clusters_genre.csv", mime="text/csv")

        st.subheader("Saved artifacts")
        st.write("Scaler:", ART_SCALER)
        st.write("Model:", ART_MODEL)
    except Exception as e:
        st.error("Processing error: " + str(e))
else:
    st.info("Upload your Mall_Customers.csv to retrain or use existing with-genre artifacts.")