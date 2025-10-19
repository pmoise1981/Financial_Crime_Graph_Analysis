# app/streamlit_app.py
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
from pathlib import Path

from src.data_source import get_dataframes
from src.features import compute_graph_features
from src.models import train_and_evaluate
from src.visualize import build_pyvis_html

st.set_page_config(page_title="Financial Crime Risk Graph (Demo)", layout="wide")
st.title("Financial Crime Risk Graph (Demo)")

DATA_DIR = Path("data/processed")

# -----------------------------
# 1) Load data
# -----------------------------
source = st.sidebar.selectbox("Data source", ["elliptic", "generic_csv"], index=1)
st.sidebar.caption("Switch to 'elliptic' only if you've ingested that dataset.")

try:
    edges_df, labels_df = get_dataframes(source=source, data_dir=str(DATA_DIR))
except Exception as ex:
    st.error(f"Processed data not found under {DATA_DIR}. Run the ingest step first. \n\n{ex}")
    st.stop()

st.subheader("Transactions sample")
st.dataframe(edges_df.head(), use_container_width=True)

# -----------------------------
# 2) Build graph + features
# -----------------------------
st.subheader("Build features")
k_sample = st.slider("Betweenness sample size (k)", min_value=200, max_value=2000, value=400, step=100)
with st.spinner("Computing graph features..."):
    G = nx.from_pandas_edgelist(edges_df, source="src_account", target="dst_account", create_using=nx.DiGraph())
    feat = compute_graph_features(G, k_btw=k_sample)

# Join labels if present
if "account_id" not in feat.columns:
    feat = feat.reset_index().rename(columns={"index": "account_id"})

if labels_df is not None and not labels_df.empty:
    feat = feat.merge(labels_df, on="account_id", how="left")
    feat["label_suspicious"] = feat["label_suspicious"].fillna(0).astype(int)

st.success(f"Features computed for {len(feat):,} accounts.")
st.dataframe(feat.head(10), use_container_width=True)

# -----------------------------
# 3) Train model (if labels)
# -----------------------------
st.subheader("Train a baseline model")
if "label_suspicious" in feat.columns:
    if st.button("Train Logistic Regression"):
        with st.spinner("Training..."):
            results = train_and_evaluate(feat.dropna())
        col1, col2 = st.columns(2)
        with col1:
            st.plotly_chart(results["roc_fig"], use_container_width=True)
        with col2:
            st.plotly_chart(results["pr_fig"], use_container_width=True)

        st.metric("ROC AUC", f"{results['roc_auc']:.3f}")
        st.metric("PR AUC", f"{results['pr_auc']:.3f}")
        st.caption("Higher PR AUC usually matters more for rare-fraud detection.")
        st.subheader("Feature Weights (explainability)")
        st.dataframe(results["coef_df"], use_container_width=True)
else:
    st.info("No labels available; skip training or ingest a labeled dataset.")

# -----------------------------
# 4) Interactive network view
# -----------------------------
st.subheader("Interactive network")
st.caption("Renders a PyVis HTML you can open in a new tab. Useful for showing clusters/mules.")
max_edges = st.slider("Max edges to render", 500, 5000, 1500, step=500)

if st.button("Build interactive graph"):
    with st.spinner("Building interactive network (PyVis)..."):
        # Use betweenness as the node score (if computed)
        score_df = feat[["account_id", "betweenness"]].rename(columns={"betweenness": "score"})
        out_html = build_pyvis_html(edges=edges_df, node_scores=score_df, out_html="graph.html", max_edges=max_edges)
    st.success("Graph created.")
    st.markdown(f"[Open interactive graph]({out_html})")

