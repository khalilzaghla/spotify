import json
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch_geometric.nn import Node2Vec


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


def get_or_train_node2vec(edge_index: torch.Tensor, num_nodes: int, seed: int, device: torch.device) -> torch.Tensor:
    """Trains or loads cached unsupervised Node2Vec embeddings Z [N, 64] on edge_index only."""
    cache_path = Path(f"early_experiments/processed/node2vec/spotify_n2v_d64_seed{seed}.pt")
    if cache_path.exists():
        return torch.load(cache_path, map_location="cpu", weights_only=True)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # num_negative_samples=1, walk_length=20, context_size=10, walks_per_node=10
    # Uses sparse=True for fast GPU/CPU updates on 148k nodes
    n2v = Node2Vec(
        edge_index=edge_index,
        embedding_dim=64,
        walk_length=20,
        context_size=10,
        walks_per_node=10,
        num_negative_samples=1,
        p=1.0,
        q=1.0,
        num_nodes=num_nodes,
        sparse=True,
    ).to(device)

    # num_workers=0 is safest on Windows
    loader = n2v.loader(batch_size=256, shuffle=True, num_workers=0)
    optimizer = torch.optim.SparseAdam(list(n2v.parameters()), lr=0.01)

    n2v.train()
    for epoch in range(1, 31):
        total_loss = 0.0
        for pos_rw, neg_rw in loader:
            optimizer.zero_grad()
            loss = n2v.loss(pos_rw.to(device), neg_rw.to(device))
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        if epoch % 10 == 0:
            print(f"  [Seed {seed}] Node2Vec Epoch {epoch:02d}/30 | Loss: {total_loss / len(loader):.4f}")

    n2v.eval()
    with torch.no_grad():
        z = n2v().detach().cpu()

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(z, cache_path)
    return z


def train_classifier_seed(x: torch.Tensor, y: torch.Tensor, tr_mask, va_mask, te_mask, num_classes: int, seed: int, device):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    x, y = x.to(device), y.to(device)
    tr_mask, va_mask, te_mask = tr_mask.to(device), va_mask.to(device), te_mask.to(device)

    model = TabularMLP(in_dim=x.size(1), hidden_dim=128, num_classes=num_classes, dropout=0.5).to(device)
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
    x_enriched = torch.load("early_experiments/processed/spotify_x_enriched.pt", weights_only=True)
    num_classes = int(data.y.max().item()) + 1
    seeds = [42, 123, 456, 789, 1024]

    # Step A: Generate/load cached Node2Vec embeddings Z for all 5 seeds
    z_per_seed = {}
    for s in seeds:
        print(f"Preparing Node2Vec embeddings for seed {s}...")
        z_per_seed[s] = get_or_train_node2vec(data.edge_index, data.num_nodes, s, device)

    # Step B: Evaluate Node2Vec-only and Node2Vec + Enriched Tabular
    for variant_name, build_fn in [
        ("03a_node2vec_only_mlp", lambda s: z_per_seed[s]),
        ("03b_node2vec_plus_tabular_mlp", lambda s: torch.cat([x_enriched, z_per_seed[s]], dim=1)),
    ]:
        runs = [
            train_classifier_seed(
                build_fn(s), data.y, data.train_mask, data.val_mask, data.test_mask, num_classes, s, device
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