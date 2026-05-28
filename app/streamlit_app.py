# app/streamlit_app.py
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import streamlit as st
import pandas as pd
import numpy as np
import networkx as nx
from pathlib import Path

from src.data_source import get_dataframes
from src.features import (
    GRAPH_FEATURE_COLUMNS,
    TABULAR_FEATURE_COLUMNS,
    build_modeling_table,
    compute_graph_features,
)
from src.models import train_model_family_comparison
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
st.subheader("Build graph and modeling features")
k_sample = st.slider("Betweenness sample size (k)", min_value=200, max_value=2000, value=400, step=100)
with st.spinner("Computing graph features..."):
    G = nx.from_pandas_edgelist(edges_df, source="src_account", target="dst_account", create_using=nx.DiGraph())
    graph_feat = compute_graph_features(G, k_btw=k_sample)

# Join labels if present
if "account_id" not in graph_feat.columns:
    graph_feat = graph_feat.reset_index().rename(columns={"index": "account_id"})

modeling_table = build_modeling_table(edges_df, graph_feat, labels_df)

st.success(f"Modeling table built for {len(modeling_table):,} accounts.")
col_a, col_b, col_c = st.columns(3)
col_a.metric("Tabular features", len(TABULAR_FEATURE_COLUMNS))
col_b.metric("Graph features", len(GRAPH_FEATURE_COLUMNS))
col_c.metric("Fused features", len(TABULAR_FEATURE_COLUMNS) + len(GRAPH_FEATURE_COLUMNS))
st.dataframe(modeling_table.head(10), use_container_width=True)

# -----------------------------
# 3) Compare model families (if labels)
# -----------------------------
st.subheader("Compare tabular vs graph vs fused models")
st.caption(
    "All three models use the same labels and train/test split. "
    "Fusion is only treated as stronger when it beats the best single-view model on the held-out set."
)
if "label_suspicious" in modeling_table.columns:
    label_counts = modeling_table["label_suspicious"].value_counts().rename_axis("label").reset_index(name="rows")
    st.dataframe(label_counts, use_container_width=True)
    if st.button("Run model comparison"):
        with st.spinner("Training tabular-only, graph-only, and fused models..."):
            results = train_model_family_comparison(modeling_table.dropna(subset=["label_suspicious"]))

        metrics_df = results["metrics_df"]
        st.plotly_chart(results["metric_fig"], use_container_width=True)
        st.dataframe(metrics_df, use_container_width=True)

        lift = results["fusion_lift_vs_best_single_pr_auc"]
        lift_label = "Fusion lift vs best single-view PR AUC"
        if np.isnan(lift):
            st.metric(lift_label, "n/a")
        else:
            st.metric(lift_label, f"{lift:+.3f}")
            if lift > 0:
                st.success(
                    "Fusion improved the held-out precision-recall result, which means the tabular and graph signals are complementary in this dataset."
                )
            else:
                st.warning(
                    "Fusion did not beat the best single-view model on this split. That is useful evidence too: the dataset may not contain complementary signal, or the fusion model needs richer features."
                )

        st.subheader("Feature weights by model")
        st.caption("Weights come from standardized logistic regression and are directional, not causal proof.")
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
        score_df = modeling_table[["account_id", "betweenness"]].rename(columns={"betweenness": "score"})
        out_html = build_pyvis_html(edges=edges_df, node_scores=score_df, out_html="graph.html", max_edges=max_edges)
    st.success("Graph created.")
    st.markdown(f"[Open interactive graph]({out_html})")
