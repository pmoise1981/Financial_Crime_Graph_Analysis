import shap, pandas as pd, joblib
FEATURES = ["deg","in_deg","out_deg","pagerank","betweenness","anomaly_score"]

def shap_summary(model_path, features_csv, out_png):
    clf = joblib.load(model_path)
    df = pd.read_csv(features_csv)
    X = df[FEATURES]
    explainer = shap.TreeExplainer(clf)
    shap_values = explainer(X)
    shap.plots.beeswarm(shap_values, show=False)
    import matplotlib.pyplot as plt
    plt.tight_layout()
    plt.savefig(out_png, dpi=160)
    return out_png
