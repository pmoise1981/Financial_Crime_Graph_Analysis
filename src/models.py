# src/models.py
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc
from sklearn.linear_model import LogisticRegression
import plotly.graph_objects as go

RANDOM_STATE = 42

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
    X = df.drop(columns=["account_id", "label_suspicious"]).values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y if y.sum() > 0 else None
    )

    clf = LogisticRegression(max_iter=200, class_weight="balanced")  # robust for class imbalance
    clf.fit(X_train, y_train)

    # Scores
    proba = clf.predict_proba(X_test)[:, 1]
    roc = roc_auc_score(y_test, proba)

    # PR curve is more informative on imbalance
    precision, recall, _ = precision_recall_curve(y_test, proba)
    pr_auc = auc(recall, precision)

    # ROC Figure
    roc_fig = go.Figure()
    roc_fig.add_trace(go.Scatter(x=[0,1], y=[0,1], mode="lines", name="Chance", line=dict(dash="dash")))
    # Build ROC curve points
    # (sklearn doesn’t return fpr,tpr directly from AUC; compute via thresholds)
    # We can recompute via a small helper:
    from sklearn.metrics import roc_curve
    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"Model (AUC={roc:.3f})"))
    roc_fig.update_layout(title="ROC Curve", xaxis_title="FPR", yaxis_title="TPR")

    # PR Figure
    pr_fig = go.Figure()
    pr_fig.add_trace(go.Scatter(x=recall, y=precision, mode="lines", name=f"Model (AUPRC={pr_auc:.3f})"))
    pr_fig.update_layout(title="Precision-Recall Curve", xaxis_title="Recall", yaxis_title="Precision")

    # Feature weights (simple interpretability)
    weights = clf.coef_.ravel()
    feature_names = [c for c in df.columns if c not in ("account_id", "label_suspicious")]
    coef_df = pd.DataFrame({"feature": feature_names, "weight": weights}).sort_values("weight", ascending=False)

    return {
        "model": clf,
        "roc_auc": float(roc),
        "pr_auc": float(pr_auc),
        "roc_fig": roc_fig,
        "pr_fig": pr_fig,
        "coef_df": coef_df,
    }

