import pandas as pd
import networkx as nx

def build_transaction_graph(txns: pd.DataFrame) -> nx.DiGraph:
    G = nx.DiGraph()
    for _, r in txns.iterrows():
        G.add_edge(int(r.src_account), int(r.dst_account), amount=float(r.amount), cross_border=int(r.cross_border))
    return G

def graph_features(G: nx.DiGraph) -> pd.DataFrame:
    deg = dict(G.degree())
    indeg = dict(G.in_degree())
    outdeg = dict(G.out_degree())
    pr = nx.pagerank(G, alpha=0.85, max_iter=100)
    btw = nx.betweenness_centrality(G, normalized=True)
    df = pd.DataFrame({
        "account_id": list(deg.keys()),
        "deg": list(deg.values()),
        "in_deg": [indeg[k] for k in deg.keys()],
        "out_deg": [outdeg[k] for k in deg.keys()],
        "pagerank": [pr[k] for k in deg.keys()],
        "betweenness": [btw[k] for k in deg.keys()],
    })
    return df
