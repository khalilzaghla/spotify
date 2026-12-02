"""Load the saved best model (D3: GAT + label propagation) and predict genres.

Existing artists use the saved features exactly. A NEW artist (not in the graph) is added as an
extra node: its attributes are computed exactly, its structural features and node2vec vector are
approximated from its collaborators (see `new_artist_features`).
"""
import ast
import json
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from torch_geometric.nn import GATConv
from torch_geometric.utils import k_hop_subgraph

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
RAW = ROOT / "data" / "raw"

COUNTRY_NAMES = {"at": "Austria", "be": "Belgium", "bg": "Bulgaria", "ca": "Canada", "ch": "Switzerland", "cz": "Czech Republic",
                 "de": "Germany", "dk": "Denmark", "ee": "Estonia", "es": "Spain", "fi": "Finland", "fr": "France",
                 "gb": "United Kingdom", "gr": "Greece", "hu": "Hungary", "ie": "Ireland", "is": "Iceland", "it": "Italy",
                 "lt": "Lithuania", "lu": "Luxembourg", "lv": "Latvia", "my": "Malaysia", "nl": "Netherlands", "no": "Norway",
                 "pl": "Poland", "pt": "Portugal", "se": "Sweden", "sk": "Slovakia", "tr": "Turkey", "tw": "Taiwan"}


class GAT(torch.nn.Module):
    # Same layers as NodeClassifier("GAT") in notebook 3, so the saved state_dict loads directly.
    def __init__(self, in_dim, hidden, n_classes):
        super().__init__()
        self.l1, self.l2 = GATConv(in_dim, hidden // 4, heads=4), GATConv(hidden, n_classes, heads=1)

    def forward(self, x, edge_index):
        return self.l2(F.relu(self.l1(x, edge_index)), edge_index)


def _parse_list(value):
    if not isinstance(value, str) or not value.startswith("["):
        return []
    try:
        return [str(t).lower().strip() for t in ast.literal_eval(value)]
    except (ValueError, SyntaxError):
        return []


class Predictor:
    def __init__(self):
        cfg = json.load(open(RES / "best_model" / "config.json"))
        info = json.load(open(RES / "classes.json"))
        self.classes = cfg["classes"]
        self.config = cfg
        self.w_gnn = cfg["ensemble_with_label_propagation"]["gnn_weight"]
        self.chart_countries = [m[len("chart_"):] for m in info["metadata_features"] if m.startswith("chart_")]
        self.country_codes = {COUNTRY_NAMES.get(c, c.upper()): c for c in self.chart_countries}   # full name -> code

        # ---- graph, labels, split, artists
        self.A = sp.load_npz(RES / "graph_adjacency.npz").tocsr()
        self.N = self.A.shape[0]
        self.deg = np.asarray(self.A.sum(1)).ravel()
        self.y = np.load(RES / "labels.npy")
        split = np.load(RES / "split.npz")
        self.train_idx, self.val_idx, self.test_idx = split["train"], split["val"], split["test"]
        self.nodes = pd.read_csv(RES / "nodes_info.csv", keep_default_na=False, na_values=[""])
        raw = pd.read_csv(RAW / "nodes.csv", usecols=["spotify_id", "genres"]).drop_duplicates("spotify_id")
        tags = self.nodes[["spotify_id"]].merge(raw, on="spotify_id", how="left")["genres"]
        self.tags = [", ".join(_parse_list(t)) for t in tags]

        # ---- saved features, in the order used by the model: attributes | topology | node2vec
        self.X_meta = np.load(RES / "features_metadata.npy")
        self.X_names = np.load(RES / "features_names_svd.npy")
        self.X_topo = np.load(RES / "features_topology.npy")
        self.Z = np.load(RES / "node2vec_embedding.npy")
        X = np.c_[self.X_meta, self.X_names, self.X_topo, self.Z].astype(np.float32)
        sc = np.load(RES / "best_model" / "scaler.npz")
        self.mean, self.scale = sc["mean"], sc["scale"]
        self.x = torch.tensor((X - self.mean) / self.scale, dtype=torch.float)
        self.edge_index = torch.tensor(np.vstack(self.A.nonzero()), dtype=torch.long)

        # ---- the GAT
        self.model = GAT(cfg["in_dim"], cfg["hidden"], len(self.classes))
        self.model.load_state_dict(torch.load(RES / "best_model" / "gnn_weights.pt", map_location="cpu", weights_only=True))
        self.model.eval()

        # ---- name n-grams: refit TF-IDF + SVD exactly as in notebook 1 (same settings and seed)
        names = pd.read_csv(RES / "nodes_info.csv")["name"].fillna("").astype(str)
        self.tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4), min_df=5, max_features=30000, lowercase=True)
        self.svd = TruncatedSVD(n_components=self.X_names.shape[1], random_state=info["seed"])
        self.svd.fit(self.tfidf.fit_transform(names))

        # ---- helpers for approximating a new artist's structural features
        e = self.X_topo[:, 1].astype(float)
        self.eig_value = float(e @ (self.A @ e) / max(e @ e, 1e-12))     # leading eigenvalue of A
        self.btw_by_degree = pd.Series(self.X_topo[:, 3]).groupby(self.deg.astype(int)).median()

        # ---- predictions for every artist in the graph
        with torch.no_grad():
            self.p_gnn = F.softmax(self.model(self.x, self.edge_index), 1).numpy()
        self.p_lp_raw = self._label_propagation()
        self.p_lp = self.p_lp_raw / np.maximum(self.p_lp_raw.sum(1, keepdims=True), 1e-12)
        self.proba = self.w_gnn * self.p_gnn + (1 - self.w_gnn) * self.p_lp
        self.pred = self.proba.argmax(1)

    def _label_propagation(self, n_iter=50):
        # Same as notebook 2: neighbour average, training artists clamped to their true genre.
        Y = np.zeros((self.N, len(self.classes)))
        Y[self.train_idx, self.y[self.train_idx]] = 1
        A_rw = (sp.diags(1 / np.maximum(self.deg, 1)) @ self.A).tocsr()
        P = Y.copy()
        for _ in range(n_iter):
            P = A_rw @ P
            P[self.train_idx] = Y[self.train_idx]
        return P

    # ------------------------------------------------------------------ existing artists
    def search(self, text, limit=50):
        names = self.nodes["name"].fillna("").astype(str)
        hit = names.str.contains(text, case=False, regex=False)
        idx = np.where(hit)[0]
        return idx[np.argsort(-self.deg[idx])][:limit]           # most-connected first

    def split_of(self, i):
        for name, idx in (("train", self.train_idx), ("validation", self.val_idx), ("test", self.test_idx)):
            if i in set(idx.tolist()):
                return name
        return "unlabelled"

    def neighbours(self, i):
        return self.A.indices[self.A.indptr[i]:self.A.indptr[i + 1]]

    # ------------------------------------------------------------------ new artist
    def new_artist_features(self, name, followers, popularity, chart_hits, collaborators):
        """Feature vector (unscaled) of a new artist. chart_hits: {country_code: number of hits}."""
        S = np.array(sorted(set(collaborators)), dtype=int)
        k = len(S)
        # metadata: exact, as in notebook 1
        meta = np.zeros(4 + len(self.chart_countries), dtype=np.float32)
        meta[0] = np.log1p(max(followers, 0))
        meta[1] = popularity
        meta[2] = len(chart_hits)
        meta[3] = np.log1p(sum(chart_hits.values()))
        for c in chart_hits:
            if c in self.chart_countries:
                meta[4 + self.chart_countries.index(c)] = 1
        # name n-grams: exact (refitted transform)
        names = self.svd.transform(self.tfidf.transform([name]))[0].astype(np.float32)
        # topology: exact for local features, approximated for global ones
        if k:
            new_deg = self.deg[S] + 1                                   # collaborators' degree once the artist is added
            tri = float(self.A[S][:, S].sum() / 2)                      # collaborations among the collaborators
            nb_deg_sum = float(new_deg.sum())
            eigen = float(self.X_topo[S, 1].sum() / self.eig_value)     # one power-iteration step
            pagerank = 0.15 / self.N + 0.85 * float((self.X_topo[S, 2] / new_deg).sum())
            btw = 0.0 if k == 1 else float(self.btw_by_degree.iloc[np.abs(self.btw_by_degree.index - k).argmin()])
            clustering = tri / (k * (k - 1) / 2) if k > 1 else 0.0
            cores = np.sort(self.X_topo[S, 8])[::-1]
            core = max(1, int(max((c for c in range(1, k + 1) if cores[c - 1] >= c), default=1)))
        else:
            tri = nb_deg_sum = eigen = pagerank = btw = clustering = 0.0
            core = 0
        topo = np.array([np.log1p(k), eigen, pagerank, btw, clustering, np.log1p(tri), np.log1p(max(nb_deg_sum - k - 2 * tri, 0)),
                         np.log1p(max(k * (k - 1) / 2 - tri, 0)), core, np.log1p(nb_deg_sum / max(k, 1)), np.log1p(k + tri)],
                        dtype=np.float32)
        # node2vec: average of the collaborators' embeddings (standard approximation for an unseen node)
        z = self.Z[S].mean(0) if k else self.Z.mean(0)
        return np.r_[meta, names, topo, z].astype(np.float32), S

    def predict_new(self, name, followers, popularity, chart_hits, collaborators, use_graph=True):
        """Return (ensemble probabilities, GAT probabilities, label-propagation probabilities or None)."""
        feats, S = self.new_artist_features(name, followers, popularity, chart_hits, collaborators if use_graph else [])
        new = self.N
        x_new = torch.tensor((feats - self.mean) / self.scale, dtype=torch.float).unsqueeze(0)
        x = torch.cat([self.x, x_new])
        s = torch.tensor(S, dtype=torch.long)
        extra = torch.stack([torch.cat([s, torch.full_like(s, new)]), torch.cat([torch.full_like(s, new), s])])
        edge_index = torch.cat([self.edge_index, extra], 1)
        # the GAT output of the new node only depends on its 2-hop neighbourhood
        subset, sub_edges, mapping, _ = k_hop_subgraph(new, 2, edge_index, relabel_nodes=True, num_nodes=self.N + 1)
        with torch.no_grad():
            p_gnn = F.softmax(self.model(x[subset], sub_edges), 1)[mapping].numpy()[0]
        if len(S):
            p_lp = self.p_lp_raw[S].mean(0)
            p_lp = p_lp / max(p_lp.sum(), 1e-12)
            return self.w_gnn * p_gnn + (1 - self.w_gnn) * p_lp, p_gnn, p_lp
        return p_gnn, p_gnn, None                                       # no collaborators: label propagation has nothing to spread
