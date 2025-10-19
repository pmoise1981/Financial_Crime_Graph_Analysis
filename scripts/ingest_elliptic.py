#!/usr/bin/env python3
import os, argparse, pandas as pd

def main(src_dir, out_dir="data/raw"):
    os.makedirs(out_dir, exist_ok=True)

    # Edges
    edges = pd.read_csv(os.path.join(src_dir, "elliptic_txs_edgelist.csv"))
    if {"txId1","txId2"}.issubset(edges.columns):
        edges = edges.rename(columns={"txId1":"src_account","txId2":"dst_account"})
    elif {"source","target"}.issubset(edges.columns):
        edges = edges.rename(columns={"source":"src_account","target":"dst_account"})
    else:
        raise SystemExit("Edge file columns not recognized in elliptic_txs_edgelist.csv")

    # Labels
    classes = pd.read_csv(os.path.join(src_dir, "elliptic_txs_classes.csv"))
    classes = classes.rename(columns={"txId":"txn_id","class":"cls"})
    # illicit=1, licit=0; drop unknown
    classes["label_suspicious"] = classes["cls"].map({"1":1,"2":0,1:1,2:0})
    classes = classes.dropna(subset=["label_suspicious"]).astype({"label_suspicious":int})

    # Join: label on destination node
    tx = edges.merge(classes, left_on="dst_account", right_on="txn_id", how="inner")
    # Fill required columns not present in Elliptic
    tx["amount"] = 0.0
    tx["cross_border"] = 0
    tx = tx[["txn_id","src_account","dst_account","amount","cross_border","label_suspicious"]]

    accounts = pd.DataFrame({
        "account_id": pd.unique(pd.concat([tx["src_account"], tx["dst_account"]]))
    })

    os.makedirs(out_dir, exist_ok=True)
    tx.to_csv(os.path.join(out_dir, "transactions.csv"), index=False)
    accounts.to_csv(os.path.join(out_dir, "accounts.csv"), index=False)
    print(f"Wrote {len(tx):,} transactions and {len(accounts):,} accounts to {out_dir}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="Directory containing Elliptic CSVs")
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()
    main(args.src, args.out)

