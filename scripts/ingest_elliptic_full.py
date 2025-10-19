#!/usr/bin/env python3
"""
Elliptic (full) ingestor:
- Reads elliptic_txs_edgelist.csv and elliptic_txs_classes.csv from data/raw/
- Converts to the app's expected processed format under data/processed/:
    edges.csv      -> src_account,dst_account,amount
    labels.csv     -> account_id,label_suspicious  (1=illicit, 0=licit)
- Drops unknown-class transactions; keeps only edges whose endpoints are labeled.
"""

from __future__ import annotations
from pathlib import Path
import pandas as pd

RAW = Path("data/raw")
OUT = Path("data/processed")
OUT.mkdir(parents=True, exist_ok=True)

EDGE_PATH = RAW / "elliptic_txs_edgelist.csv"
CLASS_PATH = RAW / "elliptic_txs_classes.csv"
FEAT_PATH  = RAW / "elliptic_txs_features.csv"  # optional; not required

def read_classes(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    # Elliptic classes file may be with or without header.
    # Accept both formats robustly.
    try:
        df = pd.read_csv(path)
    except Exception:
        df = pd.read_csv(path, header=None, names=["tx_id", "class"])
    # Normalize column names if they vary
    cols_lower = {c.lower(): c for c in df.columns}
    if "tx_id" not in df.columns:
        for cand in df.columns:
            if cand.lower() in {"txid", "tx_id", "tx", "transaction"}:
                df = df.rename(columns={cand: "tx_id"})
                break
    if "class" not in df.columns:
        for cand in df.columns:
            if cand.lower() in {"class", "label", "y"}:
                df = df.rename(columns={cand: "class"})
                break

    if not {"tx_id", "class"} <= set(df.columns):
        raise ValueError("Could not find tx_id/class columns in classes file.")

    # Map to {0,1}, drop unknowns
    def norm_class(v):
        s = str(v).strip().lower()
        if s in {"1", "illicit"}:
            return 1
        if s in {"2", "licit", "0"}:
            # some dumps use 2 for licit; app expects 0 for negative class
            return 0
        # unknown/3/NaN -> None -> dropped
        return None

    df["label_suspicious"] = df["class"].map(norm_class)
    df = df.dropna(subset=["label_suspicious"]).copy()
    df["label_suspicious"] = df["label_suspicious"].astype(int)
    df["account_id"] = df["tx_id"].astype(str)
    return df[["account_id", "label_suspicious"]]

def read_edges(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    # Accept with/without header
    try:
        e = pd.read_csv(path)
    except Exception:
        e = pd.read_csv(path, header=None, names=["src", "dst"])
    # Normalize names
    rename = {}
    for c in e.columns:
        lc = c.lower()
        if lc in {"src", "source", "txid_1", "tx1", "from"}:
            rename[c] = "src_account"
        if lc in {"dst", "dest", "txid_2", "tx2", "to"}:
            rename[c] = "dst_account"
    e = e.rename(columns=rename)
    if not {"src_account", "dst_account"} <= set(e.columns):
        # try positional fallback
        if len(e.columns) >= 2:
            e = e.rename(columns={e.columns[0]: "src_account", e.columns[1]: "dst_account"})
        else:
            raise ValueError("Edge list must have at least two columns.")
    e["src_account"] = e["src_account"].astype(str)
    e["dst_account"] = e["dst_account"].astype(str)
    e["amount"] = 1.0  # Elliptic has no per-edge amount; use 1.0 as weight
    return e[["src_account", "dst_account", "amount"]]

def main():
    labels = read_classes(CLASS_PATH)
    edges = read_edges(EDGE_PATH)

    labeled_nodes = set(labels["account_id"])
    # Keep edges only if both endpoints have labels (licit or illicit)
    edges = edges[edges["src_account"].isin(labeled_nodes) & edges["dst_account"].isin(labeled_nodes)].copy()

    # Save
    edges_out  = OUT / "edges.csv"
    labels_out = OUT / "labels.csv"
    edges.to_csv(edges_out, index=False)
    labels.to_csv(labels_out, index=False)

    vc = labels["label_suspicious"].value_counts().to_dict()
    print(f"✅ wrote {edges_out} ({len(edges):,} edges)")
    print(f"✅ wrote {labels_out} ({len(labels):,} labeled tx nodes)")
    print(f"   class balance: {vc}  (1=illicit, 0=licit)")

if __name__ == "__main__":
    main()

    
