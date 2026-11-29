"""
Step 1: Raw CSV exploration, Giant Connected Component extraction,
leakage-free feature engineering, homophily audit, and PyG Data export
for Spotify Artist Genre Classification.
"""

import ast
import json
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
import torch
from sklearn.preprocessing import StandardScaler
from torch_geometric.data import Data
from torch_geometric.utils import degree, homophily, remove_self_loops, to_undirected

MACRO_GENRES = {
    "pop": ["pop"],
    "hip_hop": ["hip hop", "rap", "trap", "drill"],
    "rock": ["rock", "metal", "punk", "grunge"],
    "electronic": ["electronic", "edm", "house", "techno", "dubstep", "trance"],
    "latin": ["latin", "reggaeton", "salsa", "corrido", "urbano"],
    "rnb": ["r&b", "soul", "funk"],
    "country_folk": ["country", "folk", "americana", "bluegrass"],
    "indie_alt": ["indie", "alternative"],
}


def parse_list_col(val) -> list:
    if pd.isna(val) or str(val).strip() in ("", "[]", "nan", "None"):
        return []
    try:
        parsed = ast.literal_eval(str(val))
        return [str(x).lower().strip() for x in parsed] if isinstance(parsed, list) else []
    except Exception:
        return []


def map_macro_genre(genre_list: list) -> int:
    if not genre_list:
        return -1
    joined = " | ".join(genre_list)
    for idx, (_, keywords) in enumerate(MACRO_GENRES.items()):
        if any(kw in joined for kw in keywords):
            return idx
    return -1


def create_stratified_splits(y: torch.Tensor, train_ratio=0.6, val_ratio=0.2, seed=42):
    g = torch.Generator().manual_seed(seed)
    n = y.size(0)
    train_mask = torch.zeros(n, dtype=torch.bool)
    val_mask = torch.zeros(n, dtype=torch.bool)
    test_mask = torch.zeros(n, dtype=torch.bool)

    for c in [c.item() for c in torch.unique(y) if c.item() >= 0]:
        idx = (y == c).nonzero(as_tuple=True)[0]
        perm = idx[torch.randperm(idx.size(0), generator=g)]
        n_tr = int(len(perm) * train_ratio)
        n_va = int(len(perm) * val_ratio)
        train_mask[perm[:n_tr]] = True
        val_mask[perm[n_tr : n_tr + n_va]] = True
        test_mask[perm[n_tr + n_va :]] = True

    return train_mask, val_mask, test_mask


def explore_and_build(
    raw_dir: str = "data/raw/spotify",
    processed_dir: str = "data/processed/spotify",
    audit_path: str = "docs/dataset_audits/01_spotify_genre_exploration.json",
    split_seed: int = 42,
):
    nodes_path = Path(raw_dir) / "nodes.csv"
    edges_path = Path(raw_dir) / "edges.csv"

    nodes_df = pd.read_csv(nodes_path)
    edges_df = pd.read_csv(edges_path)

    raw_stats = {
        "raw_nodes_rows": int(len(nodes_df)),
        "raw_unique_spotify_ids": int(nodes_df["spotify_id"].nunique()),
        "raw_edges_rows": int(len(edges_df)),
        "columns_nodes": list(nodes_df.columns),
        "columns_edges": list(edges_df.columns),
        "null_counts_nodes": nodes_df.isna().sum().to_dict(),
    }

    # 1. Deduplicate nodes & map IDs
    nodes_df = nodes_df.drop_duplicates(subset=["spotify_id"]).reset_index(drop=True)
    id_to_idx = {sid: i for i, sid in enumerate(nodes_df["spotify_id"])}

    src = edges_df["id_0"].map(id_to_idx)
    dst = edges_df["id_1"].map(id_to_idx)
    valid = src.notna() & dst.notna()
    edge_index = torch.tensor(
        np.vstack([src[valid].astype(int), dst[valid].astype(int)]), dtype=torch.long
    )
    edge_index, _ = remove_self_loops(edge_index)
    edge_index = to_undirected(edge_index, num_nodes=len(nodes_df))

    # 2. Connected components audit & LCC extraction
    row, col = edge_index.numpy()
    adj = sp.csr_matrix((np.ones(len(row)), (row, col)), shape=(len(nodes_df), len(nodes_df)))
    n_components, comp_labels = connected_components(adj, directed=False)
    comp_sizes = np.bincount(comp_labels)
    lcc_id = int(comp_sizes.argmax())
    keep_mask = comp_labels == lcc_id

    nodes_lcc = nodes_df[keep_mask].reset_index(drop=True)
    old_to_new = {old_i: new_i for new_i, old_i in enumerate(np.where(keep_mask)[0])}
    edge_keep = np.isin(row, list(old_to_new.keys())) & np.isin(col, list(old_to_new.keys()))
    lcc_edge_index = to_undirected(
        torch.tensor(
            np.vstack([
                [old_to_new[r] for r in row[edge_keep]],
                [old_to_new[c] for c in col[edge_keep]],
            ]),
            dtype=torch.long,
        )
    )

    num_nodes = len(nodes_lcc)
    deg = degree(lcc_edge_index[0], num_nodes=num_nodes).numpy()

    # 3. Genre exploration & macro-genre label construction
    parsed_genres = [parse_list_col(g) for g in nodes_lcc["genres"]]
    raw_tag_counter = Counter(tag for tags in parsed_genres for tag in tags)
    y_genre = torch.tensor([map_macro_genre(g) for g in parsed_genres], dtype=torch.long)

    # 4. Leakage-free node feature matrix X (strictly excludes `genres`)
    parsed_charts = [parse_list_col(c) for c in nodes_lcc["chart_hits"]]
    followers_log = np.log1p(nodes_lcc["followers"].fillna(0).clip(lower=0).values)
    popularity = nodes_lcc["popularity"].fillna(0).values
    chart_count = np.array([len(c) for c in parsed_charts], dtype=float)
    has_chart = (chart_count > 0).astype(float)
    deg_log = np.log1p(deg)

    x_raw = np.column_stack([followers_log, popularity, chart_count, has_chart, deg_log])
    x_scaled = torch.tensor(StandardScaler().fit_transform(x_raw), dtype=torch.float)

    # 5. Deterministic splits & homophily calculation
    tr_mask, va_mask, te_mask = create_stratified_splits(y_genre, seed=split_seed)
    labeled_mask = y_genre >= 0
    labeled_edges = labeled_mask[lcc_edge_index[0]] & labeled_mask[lcc_edge_index[1]]
    edge_hom = homophily(lcc_edge_index[:, labeled_edges], y_genre, method="edge")
    node_hom = homophily(lcc_edge_index[:, labeled_edges], y_genre, method="node")

    data = Data(
        x=x_scaled,
        edge_index=lcc_edge_index,
        y=y_genre,
        train_mask=tr_mask,
        val_mask=va_mask,
        test_mask=te_mask,
    )

    Path(processed_dir).mkdir(parents=True, exist_ok=True)
    torch.save(data, Path(processed_dir) / "spotify_genre_lcc.pt")

    class_names = list(MACRO_GENRES.keys())
    class_counts = {
        class_names[i]: int((y_genre == i).sum().item()) for i in range(len(class_names))
    }

    report = {
        "raw_audit": raw_stats,
        "graph_topology_lcc": {
            "total_connected_components": int(n_components),
            "lcc_nodes": int(num_nodes),
            "lcc_node_coverage_pct": round(100.0 * num_nodes / len(nodes_df), 2),
            "lcc_undirected_edge_entries": int(lcc_edge_index.size(1)),
            "degree_min": int(deg.min()),
            "degree_median": float(np.median(deg)),
            "degree_mean": round(float(deg.mean()), 2),
            "degree_max": int(deg.max()),
        },
        "genre_label_audit": {
            "top_15_raw_genre_tags": dict(raw_tag_counter.most_common(15)),
            "labeled_nodes_count": int(labeled_mask.sum().item()),
            "unlabeled_context_nodes_count": int((~labeled_mask).sum().item()),
            "macro_class_distribution": class_counts,
            "edge_homophily_labeled_subgraph": round(float(edge_hom), 4),
            "node_homophily_labeled_subgraph": round(float(node_hom), 4),
        },
        "features_and_splits": {
            "feature_names": ["log1p_followers", "popularity", "chart_count", "has_chart", "log1p_degree"],
            "feature_dim": int(x_scaled.size(1)),
            "split_seed": split_seed,
            "train_nodes": int(tr_mask.sum().item()),
            "val_nodes": int(va_mask.sum().item()),
            "test_nodes": int(te_mask.sum().item()),
        },
    }

    Path(audit_path).parent.mkdir(parents=True, exist_ok=True)
    with open(audit_path, "w") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    return data, report


if __name__ == "__main__":
    explore_and_build()