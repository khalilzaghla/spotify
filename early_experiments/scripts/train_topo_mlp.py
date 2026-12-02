import json
import random
import time
from pathlib import Path
import networkx as nx
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from torch_geometric.utils import to_networkx


def build_enriched_features(data) -> torch.Tensor:
    """Computes 4 classical topological features and concatenates them to data.x."""
    G = to_networkx(data, to_undirected=True)
    G.remove_edges_from(nx.selfloop_edges(G))

    clustering = np.array([v for _, v in sorted(nx.clustering(G).items())])
    pagerank = np.array([v for _, v in sorted(nx.pagerank(G, alpha=0.85).items())])
    core_num = np.array([v for _, v in sorted(nx.core_number(G).items())])
    approx_btw = np.array([
        v for _, v in sorted(nx.betweenness_centrality(G, k=256, seed=42).items())
    ])

    topo_raw = np.column_stack([
        clustering,
        np.log1p(pagerank * 1e5),
        np.log1p(core_num),
        np.log1p(approx_btw * 1e5),
    ])
    topo_scaled = torch.tensor(StandardScaler().fit_transform(topo_raw), dtype=torch.float)
    return torch.cat([data.x, topo_scaled], dim=1)  # Shape: [148380, 9]


class TabularMLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


@torch.no_grad()
def evaluate(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, num_classes: int) -> dict:
    probs = F.softmax(logits[mask], dim=-1).cpu().numpy()
    preds = logits[mask].argmax(dim=-1).cpu().numpy()
    y_true = y[mask].cpu().numpy()
    y_onehot = np.eye(num_classes)[y_true]

    return {
        "micro_f1": float(f1_score(y_true, preds, average="micro")),
        "macro_f1": float(f1_score(y_true, preds, average="macro")),
        "roc_auc_ovr": float(roc_auc_score(y_onehot, probs, multi_class="ovr", average="macro")),
        "pr_auc_macro": float(average_precision_score(y_onehot, probs, average="macro")),
    }


def train_single_seed(x: torch.Tensor, y: torch.Tensor, tr_mask, va_mask, te_mask, num_classes: int, seed: int, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    x, y = x.to(device), y.to(device)
    tr_mask, va_mask, te_mask = tr_mask.to(device), va_mask.to(device), te_mask.to(device)

    model = TabularMLP(in_dim=x.size(1), hidden_dim=64, num_classes=num_classes, dropout=0.5).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    best_val_f1 = -1.0
    best_logits = None
    patience = 50
    wait = 0
    t0 = time.perf_counter()

    for _ in range(1, 301):
        model.train()
        optimizer.zero_grad()
        out = model(x)
        loss = F.cross_entropy(out[tr_mask], y[tr_mask])
        loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            logits = model(x)
            val_res = evaluate(logits, y, va_mask, num_classes)

        if val_res["macro_f1"] > best_val_f1:
            best_val_f1 = val_res["macro_f1"]
            best_logits = logits.detach().clone()
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    test_res = evaluate(best_logits, y, te_mask, num_classes)
    test_res["train_time_sec"] = round(time.perf_counter() - t0, 3)
    return test_res


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = torch.load("early_experiments/processed/spotify_genre_lcc.pt", weights_only=False)
    num_classes = int(data.y.max().item()) + 1
    seeds = [42, 123, 456, 789, 1024]

    # Cache enriched features so NetworkX only runs once
    cache_file = Path("early_experiments/processed/spotify_x_enriched.pt")
    if cache_file.exists():
        x_enriched = torch.load(cache_file, weights_only=True)
    else:
        print("Computing classical topological features...")
        x_enriched = build_enriched_features(data)
        torch.save(x_enriched, cache_file)

    for variant_name, feat_matrix in [
        ("01_metadata_only_mlp", data.x),
        ("02_metadata_plus_topo_mlp", x_enriched),
    ]:
        runs = [
            train_single_seed(
                feat_matrix, data.y, data.train_mask, data.val_mask, data.test_mask, num_classes, s, device
            )
            for s in seeds
        ]
        summary = {
            k: {"mean": round(float(np.mean([r[k] for r in runs])), 4), "std": round(float(np.std([r[k] for r in runs])), 4)}
            for k in runs[0]
        }
        Path("early_experiments/results/experiments").mkdir(parents=True, exist_ok=True)
        with open(f"early_experiments/results/experiments/{variant_name}.json", "w") as f:
            json.dump({"variant": variant_name, "per_seed": runs, "summary": summary}, f, indent=2)

        print(f"\n=== {variant_name} (Mean ± SD) ===")
        for k, v in summary.items():
            print(f"  {k}: {v['mean']} ± {v['std']}")


if __name__ == "__main__":
    main()