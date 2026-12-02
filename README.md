# Spotify Artist Genre Classification with Graph ML

Predict the **macro-genre** of an artist from the Spotify artist **collaboration network** (node classification), and compare three generations of graph machine learning: hand-crafted features, shallow embeddings and GNNs, plus hybrids.

**Best model:** an ensemble of a **GAT** (on attributes + topology + node2vec) and **label propagation**, with **0.591 test macro-F1** (0.656 accuracy) on 9 genres.

---

## Data

**Source:** [Spotify Artist Feature Collaboration Network](https://www.kaggle.com/datasets/jfreyberg/spotify-artist-feature-collaboration-network) (Kaggle). The two CSV files are **included in this repository** in `data/raw/`, so no download is needed.

| File | Rows | Columns |
|---|---|---|
| `nodes.csv` | 156,422 artists | `spotify_id`, `name`, `followers`, `popularity` (0–100), `genres` (list of Spotify genre tags), `chart_hits` (list of `country (number of hits)`) |
| `edges.csv` | 300,386 collaborations | `id_0`, `id_1`: the Spotify ids of two artists who collaborated |

- We keep the largest connected component: **148,380 artists, 296,763 collaborations**.
- **Labels:** the ~4,700 Spotify genre tags are mapped to **9 macro-genres** (classical_jazz, latin, hip_hop, world_regional, rnb_soul, country_folk, rock, electronic, pop) with whole-word keyword rules and a majority vote. 30% of artists get a label; the others stay in the graph as context.
- The `genres` column is used **only to build the labels**, never as an input feature.
- The graph is strongly **homophilous**: 63% of collaborations join two artists of the same genre (3.7× chance).
- Split: stratified 60 / 20 / 20 of the labelled artists, the same for every method. Main metric: **macro-F1** (imbalanced classes).

## Approaches tested

| Family | Methods | Best test macro-F1 |
|---|---|---|
| Baseline | majority class | 0.050 |
| **A.** Feature-based | structural features (degree, centralities, clustering, graphlets, k-core) + metadata + name n-grams → LogReg / Random Forest / Gradient Boosting | 0.396 |
| **B.** Shallow | node2vec + LogReg, label propagation, Correct & Smooth | 0.563 |
| **C.** GNN | GCN, GraphSAGE, GAT (with an MLP control that ignores the graph) | 0.518 |
| **D.** Hybrid | D1: GNN on [attributes ‖ node2vec]; D2: GNN + Correct & Smooth; D3: ensemble GNN + label propagation | **0.591** |

Key findings:
- Metadata alone is weak (~0.21); the graph carries most of the signal. With the same input, message passing lifts the MLP from 0.289 to 0.518 (GAT).
- Label propagation reaches 0.547 with no features at all, thanks to homophily.
- Genres that mostly collaborate outside their own scene (rnb_soul, rock, country_folk) stay the hardest for every method.

## Best model

`D3 | Ensemble GAT + label propagation`, chosen on validation macro-F1 (0.585):
- **GAT** (2 layers, hidden 64, 4 heads) on attributes + topology + node2vec (173 features), Adam lr 0.02, early stopping on validation;
- final prediction = **0.7 × GAT probabilities + 0.3 × label propagation probabilities**;
- test macro-F1 **0.591 ± 0.002** (3 seeds), accuracy 0.656.

Saved in `results/best_model/`: `gnn_weights.pt`, `config.json`, `scaler.npz`, `test_predictions.npy`.

---

## Project structure

```
spotify/
├── data/
│   └── raw/                  nodes.csv, edges.csv
├── src/
│   ├── notebooks/
│   │   ├── 1_Data_Labels_Features.ipynb            # cleaning, labels, homophily, visualisations, attributes, split
│   │   ├── 2_Methods_A_B_C.ipynb                   # baseline + Parts A, B, C
│   │   └── 3_Hybrids_Comparison_Best_Model.ipynb   # Part D, final comparison, best model
│   └── app/
│       ├── app.py                                  # Streamlit demo of the best model
│       └── predictor.py                            # loads the saved model and predicts
├── results/
│   ├── results.csv           # one row per method (val / test macro-F1, micro-F1)
│   ├── predictions/          # validation and test predictions of every method
│   ├── best_model/           # saved best pipeline
│   └── *.npy / *.npz         # labels, split, features, node2vec embedding: written by notebooks 1–2, not in the repo
├── docs/images/              # screenshot of the demo
├── early_experiments/        # first exploration and baselines that guided the final approach;
│                             # not needed to reproduce the results (see its README)
└── requirements.txt
```

## Installation

```bash
git clone https://github.com/khalilzaghla/spotify.git
cd spotify
python -m venv venv
# Windows: .\venv\Scripts\Activate.ps1   |   macOS / Linux: source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt -f https://data.pyg.org/whl/torch-2.0.1+cpu.html
```

The PyG extensions (`torch-cluster`, `torch-scatter`, `torch-sparse`) come from the PyG wheel index; use the URL matching your torch version (replace `+cpu` with e.g. `+cu118` for GPU). The pinned versions need **Python ≤ 3.11**.

## Usage

Run the notebooks in `src/notebooks/` **in order**; each one reads what the previous one saved in `results/`:

1. `1_Data_Labels_Features.ipynb` (a few minutes)
2. `2_Methods_A_B_C.ipynb` (~1 h on CPU)
3. `3_Hybrids_Comparison_Best_Model.ipynb` (~1 h on CPU)

Paths are set at the top of each notebook (`DATA_DIR = "../../data/raw"`, `RESULTS_DIR = "../../results"`). In notebooks 2 and 3, set `QUICK_TEST = True` for a fast check that everything runs.

## Demo

A small Streamlit app uses the saved best model to predict the genre of a **new artist** from its attributes and the existing artists it collaborated with, and to explore the predictions for any artist of the graph.

```bash
pip install streamlit==1.68.0 pyarrow==19.0.1
streamlit run src/app/app.py
```

It needs the intermediate files written by notebooks 1 and 2 in `results/` (features, node2vec embedding), so run the notebooks first. The first page load takes about 30 seconds.

Describe a new artist by picking the existing artists it collaborated with and filling in its attributes; the predicted genre appears on the right.

![Demo: a new artist with Drake and Drakeo the Ruler as collaborators is predicted Hip-hop with 76% confidence](docs/images/demo.png)