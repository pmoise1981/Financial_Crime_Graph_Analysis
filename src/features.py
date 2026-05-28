# src/features.py
from __future__ import annotations
import pandas as pd
import numpy as np
import networkx as nx

TABULAR_FEATURE_COLUMNS = [
    "tx_count_sent",
    "tx_count_received",
    "amount_sent_sum",
    "amount_received_sum",
    "amount_sent_mean",
    "amount_received_mean",
    "amount_sent_max",
    "amount_received_max",
    "net_amount_flow",
    "total_amount_volume",
]

GRAPH_FEATURE_COLUMNS = [
    "in_deg",
    "out_deg",
    "degree_centrality",
    "betweenness",
]

def compute_graph_features(G: nx.DiGraph, k_btw: int = 400) -> pd.DataFrame:
    """
    Compute node-level graph features for a directed transaction network.
    
    Parameters
    ----------
    G : nx.DiGraph
        Transaction graph (src_account → dst_account).
    k_btw : int
        Approximation sample size for betweenness centrality 
        (higher = more accurate, slower).
        
    Returns
    -------
    pd.DataFrame
        Columns: [account_id, in_deg, out_deg, degree_centrality, betweenness]
    """

    # Degree features
    in_deg = dict(G.in_degree(weight=None))
    out_deg = dict(G.out_degree(weight=None))

    # Centrality (normalize by total nodes)
    deg_cent = nx.degree_centrality(G)

    # Betweenness centrality with approximation
    nodes = list(G.nodes())
    sample_size = min(k_btw, len(nodes))
    btw = nx.betweenness_centrality(G, k=sample_size, normalized=True, seed=42)

    df = pd.DataFrame({
        "account_id": list(G.nodes()),
        "in_deg": [in_deg.get(n, 0) for n in G.nodes()],
        "out_deg": [out_deg.get(n, 0) for n in G.nodes()],
        "degree_centrality": [deg_cent.get(n, 0.0) for n in G.nodes()],
        "betweenness": [btw.get(n, 0.0) for n in G.nodes()],
    })

    return df


def compute_tabular_node_features(edges: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate transaction-table attributes into node-level features.

    This creates the tabular-only view used for fair comparison against graph
    centrality features. It intentionally avoids NetworkX metrics; each feature
    comes directly from transaction rows and amounts.
    """
    if edges.empty:
        return pd.DataFrame(columns=["account_id", *TABULAR_FEATURE_COLUMNS])

    df = edges.copy()
    df["src_account"] = df["src_account"].astype(str)
    df["dst_account"] = df["dst_account"].astype(str)
    if "amount" not in df.columns:
        df["amount"] = 1.0
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)

    sent = (
        df.groupby("src_account")["amount"]
        .agg(tx_count_sent="count", amount_sent_sum="sum", amount_sent_mean="mean", amount_sent_max="max")
        .rename_axis("account_id")
        .reset_index()
    )
    received = (
        df.groupby("dst_account")["amount"]
        .agg(
            tx_count_received="count",
            amount_received_sum="sum",
            amount_received_mean="mean",
            amount_received_max="max",
        )
        .rename_axis("account_id")
        .reset_index()
    )
    nodes = pd.DataFrame(
        {
            "account_id": pd.unique(
                pd.concat([df["src_account"], df["dst_account"]], ignore_index=True)
            ).astype(str)
        }
    )
    features = nodes.merge(sent, on="account_id", how="left").merge(received, on="account_id", how="left")
    for column in TABULAR_FEATURE_COLUMNS:
        if column not in features.columns:
            features[column] = 0.0
    features[TABULAR_FEATURE_COLUMNS] = features[TABULAR_FEATURE_COLUMNS].fillna(0.0)
    features["net_amount_flow"] = features["amount_received_sum"] - features["amount_sent_sum"]
    features["total_amount_volume"] = features["amount_received_sum"] + features["amount_sent_sum"]
    return features[["account_id", *TABULAR_FEATURE_COLUMNS]]


def build_modeling_table(
    edges: pd.DataFrame,
    graph_features: pd.DataFrame,
    labels: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Merge tabular aggregates, graph-derived node properties, and labels.

    The resulting table supports three comparable model views:
    tabular-only, graph-only, and tabular+graph fusion.
    """
    tabular = compute_tabular_node_features(edges)
    graph = graph_features.copy()
    graph["account_id"] = graph["account_id"].astype(str)
    table = tabular.merge(graph, on="account_id", how="outer")

    for column in [*TABULAR_FEATURE_COLUMNS, *GRAPH_FEATURE_COLUMNS]:
        if column not in table.columns:
            table[column] = 0.0
    table[[*TABULAR_FEATURE_COLUMNS, *GRAPH_FEATURE_COLUMNS]] = table[
        [*TABULAR_FEATURE_COLUMNS, *GRAPH_FEATURE_COLUMNS]
    ].fillna(0.0)

    if labels is not None and not labels.empty:
        label_df = labels.copy()
        label_df["account_id"] = label_df["account_id"].astype(str)
        table = table.merge(label_df[["account_id", "label_suspicious"]], on="account_id", how="left")
        table["label_suspicious"] = table["label_suspicious"].fillna(0).astype(int)

    return table
