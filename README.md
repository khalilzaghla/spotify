# Spotify Artist Genre Classification — Graph Neural Network Pipeline

A graph-based pipeline for classifying Spotify artists into macro-genres using their collaboration network. Built with PyTorch Geometric.

---

## Project Structure

```
spotify/
├── archive/                          # Raw data
│   ├── nodes.csv                     # Artists (spotify_id, name, followers, popularity, genres, chart_hits)
│   └── edges.csv                     # Collaboration edges (id_0, id_1)
├── processed/
│   └── spotify_genre_lcc.pt          # Processed PyG Data object (Largest Connected Component)
├── docs/
│   └── dataset_audits/
│       └── 01_spotify_genre_exploration.json   # Audit report (topology, homophily, splits)
├── src/
│   └── data/
│       ├── explore_and_build_spotify.py        # Standalone Python script
│       └── explore_and_build_spotify.ipynb     # Modular Jupyter notebook
├── requirements.txt
└── .gitignore
```

---

## What the Pipeline Does

1. **Raw exploration** — audits node/edge counts, null rates, and column types
2. **Graph construction** — deduplicates nodes, builds an undirected edge index, removes self-loops
3. **LCC extraction** — isolates the Largest Connected Component (covers ~95% of nodes)
4. **Genre labeling** — maps 4,853 raw Spotify genre tags to 9 macro-genre classes using an exhaustive keyword mapping built from the actual data
5. **Leakage-free features** — log-followers, popularity, chart count, has-chart flag, log-degree (genres strictly excluded)
6. **Stratified splits** — reproducible 60/20/20 train/val/test masks per class
7. **Homophily audit** — edge and node homophily on the labeled subgraph
8. **Export** — saves `spotify_genre_lcc.pt` (PyG `Data` object) and a JSON audit report

### Macro-genre classes

| Index | Class | Coverage |
|---|---|---|
| 0 | `pop` | mainstream + regional pop (k-pop, j-pop, filmi, europop, …) |
| 1 | `hip_hop` | rap, trap, drill, grime, phonk — 50+ regional lineages |
| 2 | `rock` | rock, metal, punk and all sub-genres |
| 3 | `electronic` | EDM, house, techno, trance, D&B, hardstyle, … |
| 4 | `latin` | reggaeton, cumbia, sertanejo, salsa, corridos, … |
| 5 | `rnb_soul` | R&B, soul, funk, gospel |
| 6 | `country_folk` | country, folk, americana, singer-songwriter |
| 7 | `classical_jazz` | classical, opera, orchestra, jazz |
| 8 | `world_regional` | afrobeats, dancehall, reggae, bhangra, anime, … |

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/khalilzaghla/spotify.git
cd spotify
```

### 2. Create and activate a virtual environment

```bash
python -m venv venv
```

**Windows (PowerShell):**
```powershell
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

The PyG extension packages (`torch-cluster`, `torch-scatter`, `torch-sparse`) must be installed from the PyG wheel index matching your torch version and platform:

```bash
pip install torch-geometric torch-cluster torch-scatter torch-sparse \
    -f https://data.pyg.org/whl/torch-2.0.1+cpu.html
```

> **GPU support:** replace `+cpu` with `+cu118` (or your CUDA version) in the URL above, and install the matching torch wheel from [pytorch.org](https://pytorch.org/get-started/locally/) first.

---

## Usage

### Option A — Jupyter Notebook (recommended)

```bash
jupyter lab
```

Open `src/data/explore_and_build_spotify.ipynb` and run cells top to bottom.  
Each cell is self-contained with printed diagnostics at every stage.

### Option B — Python script

```bash
python src/data/explore_and_build_spotify.py
```

The script reads from `archive/`, writes the processed graph to `processed/spotify_genre_lcc.pt`, and prints the full audit report as JSON.

---

## Output

| File | Description |
|---|---|
| `processed/spotify_genre_lcc.pt` | PyG `Data` object — node features `x`, `edge_index`, labels `y`, split masks |
| `docs/dataset_audits/01_spotify_genre_exploration.json` | Full audit: topology stats, genre distribution, homophily scores, split sizes |

Load the processed graph in any downstream script:

```python
import torch
data = torch.load("processed/spotify_genre_lcc.pt")
print(data)
# Data(x=[148380, 5], edge_index=[2, 593526], y=[148380], train_mask=..., val_mask=..., test_mask=...)
```

---

## Dependencies

| Package | Version | Purpose |
|---|---|---|
| `torch` | 2.0.1 | Tensor operations |
| `torch-geometric` | 2.3.1 | Graph neural network utilities |
| `numpy` | 1.24.3 | Numerical arrays |
| `pandas` | 2.0.3 | CSV loading and manipulation |
| `scipy` | 1.11.2 | Sparse adjacency matrix, connected components |
| `scikit-learn` | 1.3.0 | Feature standardization |
| `jupyter` | 1.0.0 | Notebook interface |
| `python-dotenv` | 1.0.0 | Environment variable management |
