#!/usr/bin/env python3
"""
Ingests data into data/processed/ for the Streamlit app.

- Auto-detects either:
  A) Elliptic Kaggle dataset (elliptic_txs_*.csv), or
  B) Generic CSVs: transactions.csv (+ optional labels.csv)

Outputs (always):
  data/processed/edges.csv        # columns: src_account, dst_account, amount (optional)
  data/processed/labels.csv       # columns: account_id, label_suspicious  (0/1)

Run:
  source venv/bin/activate
  python3 scripts/ingest_full.py
"""

from pathlib import Path
import pandas as pd
import numpy as np
import sys

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

def exists_any(patterns):
    for p in patterns:
        for f in RAW_DIR.glob(p):
            return f
    return None

def ingest_elliptic():
    """Load full Elliptic dataset and write processed edges/labels."""
    print("🔹 Detected Elliptic Kaggle dataset in data/raw/")

    # Look for filenames with tolerant patterns (case-insensitive via glob wildcards)
    edgelist_path  = exists_any(["*elliptic*txs*edgelist*.csv", "*txs*edgelist*.csv"])
    features_path  = exists_any(["*elliptic*txs*features*.csv",  "*txs*features*.csv"])
    classes_path   = exists_any(["*elliptic*txs*class*.csv",     "*txs*class*.csv", "*txs*classes*.csv"])

    if not (edgelist_path and features_path and classes_path):
        print("❌ Could not find all Elliptic files (edgelist, features, classes).")
        print("   Found:", edgelist_path, features_path, classes_path)
        sys.exit(2)

    # Memory-friendly reads
    edges = pd.read_csv(edgelist_path, dtype={"txId1": str, "txId2": str})
    # features can be massive; we don’t actually need it for edges/labels output
    # but we load to validate node count; keep as light as possible
    features = pd.read_csv(features_path, header=None)
    labels = pd.read_csv(classes_path, dtype={"txId": str})

    # Normalize column names
    edges.columns = ["src_account", "dst_account"]
    if labels.columns.str.lower().tolist() in (["txid", "class"], ["txid", "label"], ["txid","Classes".lower()]):
        labels.columns = ["account_id", "label_raw"]
    else:
        # Try to coerce common variants
        lcols = [c.lower() for c in labels.columns]
        try:
            labels = labels.rename(
                columns={labels.columns[lcols.index("txid")]: "account_id",
                         labels.columns[lcols.index("class")]: "label_raw"}
            )
        except Exception:
            print(f"❌ Unrecognized label columns: {labels.columns.tolist()}")
            sys.exit(3)

    # Map Elliptic labels to binary 0/1 (licit=2→0, illicit=1→1). Unknowns → NaN then dropped.
    labels["label_suspicious"] = labels["label_raw"].map({1: 1, 2: 0})
    labels = labels.dropna(subset=["label_suspicious"]).copy()
    labels["label_suspicious"] = labels["label_suspicious"].astype(int)

    # Save outputs
    edges.to_csv(OUT_DIR / "edges.csv", index=False)
    labels[["account_id", "label_suspicious"]].to_csv(OUT_DIR / "labels.csv", index=False)

    print(f"✅ Elliptic: saved {len(edges):,} edges and {len(labels):,} labeled accounts to {OUT_DIR}/")
    print("   Label balance:")
    print(labels["label_suspicious"].value_counts(dropna=False))

def ingest_generic():
    """Load generic CSVs and write processed edges/labels (labels optional)."""
    print("🔹 Detected generic CSVs in data/raw/")

    # Transactions (required)
    tx_path = exists_any(["transactions.csv", "*tx*.csv", "*transaction*.csv"])
    if not tx_path:
        print("❌ Could not find transactions.csv in data/raw/")
        sys.exit(4)

    tx = pd.read_csv(tx_path)
    # Try to map common column names
    cols = {c.lower(): c for c in tx.columns}
    def col_like(*cands):
        for cand in cands:
            if cand in cols:
                return cols[cand]
        return None

    src_col = col_like("src", "src_account", "source", "sender", "from", "origin", "txid1")
    dst_col = col_like("dst", "dst_account", "target", "receiver", "to", "destination", "txid2")
    amt_col = col_like("amount", "amt", "value", "sum", "txn_amount")

    if not src_col or not dst_col:
        print(f"❌ Could not infer source/target columns from {tx.columns.tolist()}")
        sys.exit(5)

    edges = tx[[src_col, dst_col]].copy()
    edges.columns = ["src_account", "dst_account"]
    if amt_col:
        edges["amount"] = tx[amt_col]

    # Optional labels
    labels_path = exists_any(["labels.csv", "*label*.csv", "*class*.csv"])
    if labels_path:
        labels = pd.read_csv(labels_path)
        lcols = {c.lower(): c for c in labels.columns}
        acc_col = None
        lab_col = None
        for k in ["account_id", "account", "node", "node_id", "txid", "id"]:
            if k in lcols:
                acc_col = lcols[k]; break
        for k in ["label_suspicious", "label", "class", "target"]:
            if k in lcols:
                lab_col = lcols[k]; break
        if not (acc_col and lab_col):
            print(f"⚠️ Found {labels_path.name} but could not infer id/label columns; creating all-zero labels.")
            labels = None
        else:
            labels = labels[[acc_col, lab_col]].copy()
            labels.columns = ["account_id", "label_suspicious"]
            # Coerce to binary if possible
            labels["label_suspicious"] = (
                labels["label_suspicious"]
                .map({True:1, False:0, "illicit":1, "licit":0, "fraud":1, "normal":0, 1:1, 0:0})
                .fillna(0)
                .astype(int)
            )
    else:
        # No labels present → make zeros for all nodes we see in edges
        print("ℹ️ No labels.csv found; creating all-zero labels from node ids.")
        nodes = pd.unique(pd.concat([edges["src_account"], edges["dst_account"]], ignore_index=True))
        labels = pd.DataFrame({"account_id": nodes, "label_suspicious": 0})

    # Save outputs
    edges.to_csv(OUT_DIR / "edges.csv", index=False)
    labels.to_csv(OUT_DIR / "labels.csv", index=False)

    print(f"✅ Generic: saved {len(edges):,} edges and {len(labels):,} labels to {OUT_DIR}/")
    print("   Label balance:")
    print(labels["label_suspicious"].value_counts(dropna=False))

def main():
    # Detect which dataset we have
    has_elliptic = (
        exists_any(["*elliptic*txs*edgelist*.csv"]) or
        exists_any(["*elliptic*txs*features*.csv"]) or
        exists_any(["*elliptic*txs*class*.csv", "*elliptic*txs*classes*.csv"])
    )
    has_generic = exists_any(["transactions.csv", "*tx*.csv", "*transaction*.csv"])

    if has_elliptic:
        ingest_elliptic()
    elif has_generic:
        ingest_generic()
    else:
        print("❌ No recognizable raw dataset found in data/raw/")
        print("   Expect one of:")
        print("   • Elliptic Kaggle files: elliptic_txs_edgelist.csv, elliptic_txs_features.csv, elliptic_txs_classes.csv")
        print("   • Or generic: transactions.csv (+ optional labels.csv)")
        sys.exit(1)

if __name__ == "__main__":
    main()

