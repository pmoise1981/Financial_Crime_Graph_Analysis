# src/models.py
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
import plotly.graph_objects as go

from src.features import GRAPH_FEATURE_COLUMNS, TABULAR_FEATURE_COLUMNS

RANDOM_STATE = 42


MODEL_FAMILIES = {
    "tabular_only": TABULAR_FEATURE_COLUMNS,
    "graph_only": GRAPH_FEATURE_COLUMNS,
    "fused_tabular_graph": [*TABULAR_FEATURE_COLUMNS, *GRAPH_FEATURE_COLUMNS],
}


def _safe_split_indices(y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Create one reusable split so every model is compared on identical rows."""
    indices = np.arange(len(y))
    class_counts = y.value_counts()
    stratify = y if len(class_counts) > 1 and class_counts.min() >= 2 else None
    return train_test_split(
        indices,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=stratify,
    )


def _make_classifier() -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(max_iter=500, class_weight="balanced", random_state=RANDOM_STATE),
            ),
        ]
    )


def _classification_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    if len(np.unique(y_true)) < 2:
        roc_auc = np.nan
    else:
        roc_auc = float(roc_auc_score(y_true, y_score))

    pr_auc = float(average_precision_score(y_true, y_score)) if y_true.sum() > 0 else np.nan
    y_pred = (y_score >= 0.5).astype(int)
    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def _coefficient_frame(model: Pipeline, feature_names: list[str], model_name: str) -> pd.DataFrame:
    classifier = model.named_steps["classifier"]
    weights = classifier.coef_.ravel()
    return (
        pd.DataFrame({"model": model_name, "feature": feature_names, "weight": weights})
        .assign(abs_weight=lambda df: df["weight"].abs())
        .sort_values(["model", "abs_weight"], ascending=[True, False])
    )


def train_model_family_comparison(modeling_table: pd.DataFrame) -> dict:
    """
    Compare tabular-only, graph-only, and fused tabular+graph classifiers.

    This is the core portfolio benchmark: every model trains and tests on the
    same labeled accounts, which makes the fusion lift defensible.
    """
    if "label_suspicious" not in modeling_table.columns:
        raise RuntimeError("No labels found. Add labels.csv or ingest a labeled dataset.")

    df = modeling_table.copy()
    df["label_suspicious"] = df["label_suspicious"].fillna(0).astype(int)
    y = df["label_suspicious"]
    if y.nunique() < 2:
        raise RuntimeError("At least one suspicious and one non-suspicious label are required.")

    train_idx, test_idx = _safe_split_indices(y)
    results = []
    coefficients = []
    trained_models = {}

    for model_name, feature_columns in MODEL_FAMILIES.items():
        missing = [column for column in feature_columns if column not in df.columns]
        if missing:
            raise RuntimeError(f"Missing columns for {model_name}: {missing}")

        X = df[feature_columns].replace([np.inf, -np.inf], np.nan).fillna(0.0)
        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]
        y_train = y.iloc[train_idx].to_numpy()
        y_test = y.iloc[test_idx].to_numpy()

        model = _make_classifier()
        model.fit(X_train, y_train)
        y_score = model.predict_proba(X_test)[:, 1]
        metrics = _classification_metrics(y_test, y_score)
        results.append(
            {
                "model": model_name,
                "feature_count": len(feature_columns),
                "train_rows": int(len(train_idx)),
                "test_rows": int(len(test_idx)),
                "positive_rate_test": float(y_test.mean()),
                **metrics,
            }
        )
        coefficients.append(_coefficient_frame(model, feature_columns, model_name))
        trained_models[model_name] = model

    metrics_df = pd.DataFrame(results)
    coef_df = pd.concat(coefficients, ignore_index=True)
    best_single = metrics_df.loc[metrics_df["model"].isin(["tabular_only", "graph_only"]), "pr_auc"].max()
    fused_pr = metrics_df.loc[metrics_df["model"] == "fused_tabular_graph", "pr_auc"].iloc[0]
    fusion_lift = float(fused_pr - best_single) if pd.notna(best_single) and pd.notna(fused_pr) else np.nan

    metric_fig = go.Figure()
    for metric in ["roc_auc", "pr_auc", "f1"]:
        metric_fig.add_trace(
            go.Bar(
                x=metrics_df["model"],
                y=metrics_df[metric],
                name=metric.upper(),
            )
        )
    metric_fig.update_layout(
        title="Model Family Comparison",
        xaxis_title="Feature view",
        yaxis_title="Score",
        barmode="group",
        yaxis=dict(range=[0, 1]),
    )

    return {
        "metrics_df": metrics_df,
        "coef_df": coef_df,
        "metric_fig": metric_fig,
        "models": trained_models,
        "fusion_lift_vs_best_single_pr_auc": fusion_lift,
    }


def train_and_evaluate(features: pd.DataFrame) -> dict:
    """
    Train a simple, explainable baseline model (Logistic Regression) on the
    graph features and return metrics + Plotly figures.

    Expected columns in `features`:
      - account_id, in_deg, out_deg, degree_centrality, betweenness, [label_suspicious]
    """
    df = features.copy()
    if "label_suspicious" not in df.columns:
        raise RuntimeError("No labels found. Join labels or switch to unlabeled scoring.")

    y = df["label_suspicious"].astype(int).values
    feature_names = [c for c in df.columns if c not in ("account_id", "label_suspicious")]
    X = df[feature_names].replace([np.inf, -np.inf], np.nan).fillna(0.0).values

    stratify = y if len(np.unique(y)) > 1 and min(np.bincount(y)) >= 2 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=stratify)

    clf = LogisticRegression(max_iter=500, class_weight="balanced", random_state=RANDOM_STATE)
    clf.fit(X_train, y_train)

    # Scores
    proba = clf.predict_proba(X_test)[:, 1]
    roc = roc_auc_score(y_test, proba) if len(np.unique(y_test)) > 1 else np.nan

    # PR curve is more informative on imbalance
    precision, recall, _ = precision_recall_curve(y_test, proba)
    pr_auc = average_precision_score(y_test, proba) if y_test.sum() > 0 else np.nan

    # ROC Figure
    roc_fig = go.Figure()
    roc_fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Chance", line=dict(dash="dash")))
    if len(np.unique(y_test)) > 1:
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Model (AUC={roc:.3f})"))
    roc_fig.update_layout(title="ROC Curve", xaxis_title="FPR", yaxis_title="TPR")

    # PR Figure
    pr_fig = go.Figure()
    pr_fig.add_trace(go.Scatter(x=recall, y=precision, mode="lines", name=f"Model (AUPRC={pr_auc:.3f})"))
    pr_fig.update_layout(title="Precision-Recall Curve", xaxis_title="Recall", yaxis_title="Precision")

    # Feature weights (simple interpretability)
    weights = clf.coef_.ravel()
    coef_df = pd.DataFrame({"feature": feature_names, "weight": weights}).sort_values("weight", ascending=False)

    return {
        "model": clf,
        "roc_auc": float(roc),
        "pr_auc": float(pr_auc),
        "roc_fig": roc_fig,
        "pr_fig": pr_fig,
        "coef_df": coef_df,
    }
