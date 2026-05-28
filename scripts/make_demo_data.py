from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def _add_edge(edges: list[dict], src: str, dst: str, amount: float) -> None:
    edges.append({"src_account": src, "dst_account": dst, "amount": round(float(amount), 2)})


def build_demo_dataset(seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Build a controlled AML network where fusion should add signal.

    The labels intentionally require two conditions:
    high transaction-volume behavior and bridge-like graph position. Tabular-only
    sees high-amount decoys. Graph-only sees low-amount bridge decoys. The fused
    model can separate the intersection.
    """
    rng = np.random.default_rng(seed)
    community_a = [f"A{i:03d}" for i in range(120)]
    community_b = [f"B{i:03d}" for i in range(120)]
    high_amount_decoys = [f"H{i:03d}" for i in range(24)]
    bridge_decoys = [f"D{i:03d}" for i in range(24)]
    suspicious = [f"S{i:03d}" for i in range(28)]
    edges: list[dict] = []

    for community in [community_a, community_b]:
        for node in community:
            for _ in range(rng.integers(2, 5)):
                dst = rng.choice(community)
                if dst != node:
                    _add_edge(edges, node, dst, rng.lognormal(mean=5.0, sigma=0.4))

    for node in high_amount_decoys:
        for _ in range(7):
            _add_edge(edges, node, rng.choice(community_a), rng.lognormal(mean=9.0, sigma=0.25))
            _add_edge(edges, rng.choice(community_a), node, rng.lognormal(mean=8.7, sigma=0.25))

    for node in bridge_decoys:
        for _ in range(7):
            _add_edge(edges, rng.choice(community_a), node, rng.lognormal(mean=4.9, sigma=0.25))
            _add_edge(edges, node, rng.choice(community_b), rng.lognormal(mean=5.0, sigma=0.25))

    for node in suspicious:
        for _ in range(7):
            _add_edge(edges, rng.choice(community_a), node, rng.lognormal(mean=8.7, sigma=0.25))
            _add_edge(edges, node, rng.choice(community_b), rng.lognormal(mean=9.0, sigma=0.25))

    edges_df = pd.DataFrame(edges)
    all_nodes = sorted(set(edges_df["src_account"]).union(edges_df["dst_account"]))
    labels_df = pd.DataFrame({"account_id": all_nodes})
    labels_df["label_suspicious"] = labels_df["account_id"].isin(suspicious).astype(int)
    return edges_df, labels_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate controlled tabular/graph fusion demo data.")
    parser.add_argument("--out-dir", default="data/processed", help="Output directory for edges.csv and labels.csv.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    edges_df, labels_df = build_demo_dataset(seed=args.seed)
    edges_df.to_csv(out_dir / "edges.csv", index=False)
    labels_df.to_csv(out_dir / "labels.csv", index=False)
    print(f"Wrote {len(edges_df):,} edges and {len(labels_df):,} labels to {out_dir}")


if __name__ == "__main__":
    main()
