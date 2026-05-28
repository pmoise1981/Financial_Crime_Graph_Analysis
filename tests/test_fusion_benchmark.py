from __future__ import annotations

import unittest

import networkx as nx
import pandas as pd

from scripts.make_demo_data import build_demo_dataset
from src.features import (
    GRAPH_FEATURE_COLUMNS,
    TABULAR_FEATURE_COLUMNS,
    build_modeling_table,
    compute_graph_features,
    compute_tabular_node_features,
)
from src.models import train_model_family_comparison


class FusionBenchmarkTests(unittest.TestCase):
    def test_tabular_features_are_node_level_aggregates(self) -> None:
        edges = pd.DataFrame(
            [
                {"src_account": "A", "dst_account": "B", "amount": 10},
                {"src_account": "A", "dst_account": "C", "amount": 20},
                {"src_account": "B", "dst_account": "A", "amount": 5},
            ]
        )
        features = compute_tabular_node_features(edges)
        row_a = features.set_index("account_id").loc["A"]
        self.assertEqual(row_a["tx_count_sent"], 2)
        self.assertEqual(row_a["amount_sent_sum"], 30)
        self.assertEqual(row_a["amount_received_sum"], 5)

    def test_modeling_table_contains_all_feature_views(self) -> None:
        edges, labels = build_demo_dataset(seed=7)
        graph = nx.from_pandas_edgelist(edges, "src_account", "dst_account", create_using=nx.DiGraph())
        graph_features = compute_graph_features(graph, k_btw=50)
        table = build_modeling_table(edges, graph_features, labels)
        for column in [*TABULAR_FEATURE_COLUMNS, *GRAPH_FEATURE_COLUMNS, "label_suspicious"]:
            self.assertIn(column, table.columns)
        self.assertGreater(table["label_suspicious"].sum(), 0)

    def test_three_model_families_are_evaluated(self) -> None:
        edges, labels = build_demo_dataset(seed=11)
        graph = nx.from_pandas_edgelist(edges, "src_account", "dst_account", create_using=nx.DiGraph())
        graph_features = compute_graph_features(graph, k_btw=80)
        table = build_modeling_table(edges, graph_features, labels)
        results = train_model_family_comparison(table)
        self.assertEqual(
            set(results["metrics_df"]["model"]),
            {"tabular_only", "graph_only", "fused_tabular_graph"},
        )


if __name__ == "__main__":
    unittest.main()
