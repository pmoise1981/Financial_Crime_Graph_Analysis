# src/features.py
from __future__ import annotations
import pandas as pd
import numpy as np
import networkx as nx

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

