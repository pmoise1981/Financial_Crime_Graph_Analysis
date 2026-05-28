# Financial Crime Graph Analysis

An explainable AML/KYC portfolio project that compares three approaches to suspicious-entity detection:

- tabular transaction aggregates
- graph-derived network properties
- fused tabular + graph features

The project is designed to answer a practical modeling question: when do relationship-aware graph features add value beyond normal transaction-table features, and when does combining both views improve detection?

## Why This Matters

Traditional AML monitoring often starts with rows and columns: transaction counts, amounts, counterparties, and customer attributes. Graph analytics adds relationship context: intermediaries, bridge accounts, hubs, and paths between communities. This project turns both into node-level features and evaluates them side by side on the same labels and train/test split.

The dashboard does not assume fusion always wins. It measures:

- tabular-only model performance
- graph-only model performance
- fused model performance
- fusion lift versus the best single-view model

That makes the result defensible in an interview: fusion is valuable when the tabular and graph signals are complementary.

## Core Components

- Graph construction from `edges.csv` transaction data
- Tabular node features from transaction counts and amount aggregates
- Graph node features from in-degree, out-degree, degree centrality, and betweenness
- Three-model benchmark using standardized logistic regression
- ROC AUC, PR AUC, precision, recall, and F1 comparison
- Feature-weight table for directional interpretability
- Interactive Streamlit dashboard and PyVis graph view
- Controlled synthetic demo data where suspicious labels require both transaction-volume behavior and bridge-like graph position

## Data Format

Place processed files under `data/processed/`.

`edges.csv`

```csv
src_account,dst_account,amount
A001,B002,1250.00
```

`labels.csv`

```csv
account_id,label_suspicious
A001,0
S001,1
```

The loader also accepts common variations such as `source`, `target`, `src`, `dst`, `label`, `class`, and `is_fraud`.

## Run Locally

```bash
git clone https://github.com/pmoise1981/Financial_Crime_Graph_Analysis.git
cd Financial_Crime_Graph_Analysis
pip install -r requirements.txt

# optional: create controlled demo data for the fusion benchmark
python scripts/make_demo_data.py

# run the dashboard
streamlit run app/streamlit_app.py
```

## Tabular vs Graph vs Fusion Benchmark

The Streamlit app builds one modeling table with:

- tabular-only features from transaction rows and amounts
- graph-only features from the transaction network
- fused features combining both views

All three classifiers use the same held-out split. The app reports whether the fused model improves PR AUC over the stronger of the tabular-only and graph-only models.

This avoids the weak claim that graph fusion is always better. The stronger claim is:

> Fusion helps when financial-crime risk depends on both behavioral attributes and network position.

The included synthetic generator creates exactly that condition:

- high-amount normal decoys that can fool tabular-only models
- low-amount bridge decoys that can fool graph-only models
- suspicious nodes that combine high transaction volume with bridge-like network behavior

## Tests

```bash
python -m unittest discover -s tests
```

## Tech Stack

`Python` · `Pandas` · `NetworkX` · `Scikit-learn` · `Plotly` · `Streamlit` · `PyVis`

## Interview Framing

This project is useful because it shows model-design judgment, not just coding:

- Tabular features are easier to govern and explain but can miss network context.
- Graph features reveal hidden relationship patterns but can overflag benign hubs or bridges.
- Fused features can improve detection when both views explain different parts of the risk.
- The correct benchmark must compare all model families on the same labeled accounts and same split.
