# Early experiments

First exploration of the dataset and first baselines. They guided the final approach (for example the structural graph features and the node2vec + MLP baseline), but they are **not needed to reproduce the final results**: for that, see the three notebooks in `src/notebooks/`.

This pipeline uses an earlier genre mapping and 5 input features, so its scores are not comparable with the final ones.

| Folder | Content |
|---|---|
| `notebooks/` | `explore_and_build_spotify.ipynb`: exploration and construction of a PyG graph; `feature_based.ipynb`: first structural features |
| `scripts/` | `explore_and_build_spotify.py` (builds `processed/spotify_genre_lcc.pt`), `train_topo_mlp.py` (MLP on metadata + topology), `train_node2vec_mlp.py` (node2vec + MLP) |
| `processed/` | the PyG graph and the cached feature matrix used by the scripts |
| `results/` | `experiments/`: JSON scores of the two training scripts; `dataset_audits/`: audit report of the build script |

Run the scripts from the repository root, e.g. `python early_experiments/scripts/train_topo_mlp.py`.
