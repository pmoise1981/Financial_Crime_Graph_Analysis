# src/elliptic_loader.py
from pathlib import Path
import pandas as pd

ELLIPTIC_DIR = Path("data/raw/elliptic")

# Canonical filenames from the Kaggle Elliptic dataset
FEAT_CSV   = ELLIPTIC_DIR / "elliptic_txs_features.csv"
CLASS_CSV  = ELLIPTIC_DIR / "elliptic_txs_classes.csv"
EDGES_CSV  = ELLIPTIC_DIR / "elliptic_txs_edgelist.csv"

def elliptic_available() -> bool:
    """Return True if all expected Elliptic CSVs are present."""
    return FEAT_CSV.exists() and CLASS_CSV.exists() and EDGES_CSV.exists()

def load_elliptic(limit: int | None = None):
    """
    Load Elliptic dataset and return three DataFrames:
    - features: node_id + engineered numeric features
    - classes : node_id + label (0=licit, 1=illicit), unlabeled rows dropped
    - edges   : src, dst directed edges between transactions
    """
    # Features: first column is tx_id (node id), remaining 166 numeric features
    feat = pd.read_csv(FEAT_CSV, header=None)
    feat.rename(columns={0: "node_id"}, inplace=True)
    # Use a smaller slice if limit provided (keeps demo snappy)
    if limit:
        feat = feat.iloc[:limit, :]

    # Classes: tx_id + class label (unknown/1/2) -> map to binary (0/1)
    cls = pd.read_csv(CLASS_CSV)
    cls.rename(columns={"txId": "node_id", "class": "raw_label"}, inplace=True)
    # Keep only labeled rows (1=licit, 2=illicit)
    cls = cls[cls["raw_label"].isin([1, 2])].copy()
    cls["label"] = (cls["raw_label"] == 2).astype(int)
    cls = cls[["node_id", "label"]]

    # Edges: src, dst (as given)
    edges = pd.read_csv(EDGES_CSV)
    edges.rename(columns={"txId1": "src", "txId2": "dst"}, inplace=True)
    if limit:
        # Keep only edges where both endpoints are in our feature slice
        keep = set(feat["node_id"])
        edges = edges[edges["src"].isin(keep) & edges["dst"].isin(keep)].copy()

    return feat, cls, edges

