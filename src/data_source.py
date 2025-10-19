# src/data_source.py
from __future__ import annotations
import os
from pathlib import Path
import pandas as pd

REQUIRED_EDGE_COLS_VARIANTS = [
    {"src": "src_account", "dst": "dst_account", "amt": "amount"},
    {"src": "source", "dst": "target", "amt": "amount"},
    {"src": "src", "dst": "dst", "amt": "amount"},
    {"src": "source_account", "dst": "dest_account", "amt": "amount"},
]

def _standardize_edges(df: pd.DataFrame) -> pd.DataFrame:
    cols = set(c.lower() for c in df.columns)
    for v in REQUIRED_EDGE_COLS_VARIANTS:
        if {v["src"], v["dst"]}.issubset(cols):
            mapping = {}
            # find actual cased columns
            for k in ("src", "dst", "amt"):
                want = v[k]
                found = next((c for c in df.columns if c.lower() == want), None)
                if found:
                    if k == "src":
                        mapping[found] = "src_account"
                    elif k == "dst":
                        mapping[found] = "dst_account"
                    else:
                        mapping[found] = "amount"
            if mapping:
                df = df.rename(columns=mapping)
            break

    # fill missing amount if not present
    if "amount" not in df.columns:
        df["amount"] = 1.0

    # ensure correct dtypes
    for c in ("src_account", "dst_account"):
        if c in df.columns:
            df[c] = df[c].astype(str)
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce").fillna(0.0)
    return df[["src_account", "dst_account", "amount"]]

def _standardize_labels(df: pd.DataFrame) -> pd.DataFrame:
    # Accept variations like node_id / account / account_id and class / label / is_fraud / label_suspicious
    colmap = {}
    lower = {c.lower(): c for c in df.columns}
    acct = next((lower[k] for k in ("account_id", "account", "node_id", "node") if k in lower), None)
    lab  = next((lower[k] for k in ("label_suspicious", "label", "class", "is_fraud") if k in lower), None)
    if acct:
        colmap[acct] = "account_id"
    if lab:
        colmap[lab] = "label_suspicious"
    df = df.rename(columns=colmap)

    if "account_id" not in df.columns:
        raise RuntimeError("Labels file missing an account id column.")
    if "label_suspicious" not in df.columns:
        raise RuntimeError("Labels file missing a label column.")

    # normalize to {0,1}
    df["label_suspicious"] = (
        pd.to_numeric(df["label_suspicious"], errors="coerce")
        .fillna(0)
        .astype(int)
        .clip(0, 1)
    )
    # account_id as string for joins
    df["account_id"] = df["account_id"].astype(str)
    return df[["account_id", "label_suspicious"]]

def get_dataframes(source: str = "generic_csv", data_dir: str | os.PathLike = "data/processed"):
    """
    Load processed datasets for the app.

    Parameters
    ----------
    source : str
        Kept for UI compatibility ('generic_csv' or 'elliptic'), but we simply
        load from the processed directory either way.
    data_dir : str | Path
        Directory that must contain 'edges.csv' and (optionally) 'labels.csv'.

    Returns
    -------
    (edges_df, labels_df_or_None)
    """
    data_path = Path(data_dir)
    edges_fp = data_path / "edges.csv"
    labels_fp = data_path / "labels.csv"

    if not edges_fp.exists():
        raise RuntimeError(
            f"Processed data not found under {data_path}. Expected edges.csv (and optionally labels.csv)."
        )

    edges = pd.read_csv(edges_fp)
    edges = _standardize_edges(edges)

    labels = None
    if labels_fp.exists():
        raw_labels = pd.read_csv(labels_fp)
        if not raw_labels.empty:
            labels = _standardize_labels(raw_labels)

    return edges, labels

