# src/visualize.py
from __future__ import annotations
import pandas as pd
from pyvis.network import Network

def build_pyvis_html(edges: pd.DataFrame,
                     node_scores: pd.DataFrame | None,
                     out_html: str = "graph.html",
                     max_edges: int = 2000) -> str:
    """
    Create an interactive network (PyVis) and write to HTML.

    - edges: columns [src_account, dst_account, amount]
    - node_scores (optional): columns [account_id, score] or [account_id, betweenness]
    """
    e = edges.copy()
    if max_edges and len(e) > max_edges:
        e = e.sample(n=max_edges, random_state=42)

    net = Network(height="650px", width="100%", directed=True, notebook=False, bgcolor="#ffffff")
    net.toggle_physics(True)

    # Prepare node metrics/color by score if provided
    score_map = {}
    if node_scores is not None:
        score_col = "score" if "score" in node_scores.columns else (
            "betweenness" if "betweenness" in node_scores.columns else None
        )
        if score_col:
            score_map = dict(zip(node_scores["account_id"].astype(str), node_scores[score_col].astype(float)))

    # Add nodes
    nodes = pd.unique(pd.concat([e["src_account"], e["dst_account"]]).astype(str))
    for n in nodes:
        val = score_map.get(n, 0.0)
        title = f"Account: {n}<br>Score: {val:.4f}"
        net.add_node(n, label=n, title=title, value=val)

    # Add edges
    for row in e.itertuples(index=False):
        src, dst, amt = str(row.src_account), str(row.dst_account), getattr(row, "amount", None)
        title = f"amount={amt}" if amt is not None else ""
        net.add_edge(src, dst, title=title, value=float(amt) if amt is not None else 1.0)

    net.show(out_html)
    return out_html

