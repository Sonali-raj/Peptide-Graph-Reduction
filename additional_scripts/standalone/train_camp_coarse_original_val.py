#!/usr/bin/env python3
"""CAMP cached coarsened training with original validation and test."""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

METHODS = ("scal_vn", "gw_kgc", "nope", "gb_cgnn")
DATASETS = ("CAMP", "YADAMP")
HERE = Path(__file__).resolve().parent


def args_parser():
    p = argparse.ArgumentParser(description="CAMP: cached coarsened train, original validation/test; no coarsening.")
    p.add_argument("--method", choices=METHODS, required=True)
    p.add_argument("--cache-root", type=Path, default=Path("runs/amp_two_dataset_methods"))
    p.add_argument("--out", type=Path, default=Path("runs/amp_camp_original_val"))
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--retain-ratio", type=float, default=0.5, help="Ratio used for existing cache; does not recoarsen")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--preflight-only", action="store_true")
    a = p.parse_args()
    if a.epochs < 1 or a.patience < 1 or a.batch_size < 1 or not 0 < a.retain_ratio <= 1:
        p.error("Invalid training options")
    if a.out.resolve() == a.cache_root.resolve():
        p.error("Use a separate output directory to preserve pilot results")
    return a


def featurize(original, coarse=None):
    import numpy as np
    import torch
    from torch_geometric.data import Data
    from ogb.utils.features import get_atom_feature_dims, get_bond_feature_dims
    atom_dims, bond_dims = get_atom_feature_dims(), get_bond_feature_dims()
    nodes = np.asarray(original["node_feats"], dtype=np.int64)
    edges = np.asarray(original["edge_index"], dtype=np.int64)
    bonds = np.asarray(original["edge_attr"], dtype=np.int64)
    if coarse is None:
        assign = np.arange(len(nodes), dtype=np.int64)
        edge_index = edges
    else:
        assign = np.asarray(coarse["assignments"], dtype=np.int64).reshape(-1)
        edge_index = np.asarray(coarse["edge_index"], dtype=np.int64)
    if len(assign) != len(nodes) or assign.min() < 0:
        raise ValueError("Bad fine-to-coarse node assignment")
    n = int(assign.max()) + 1
    if set(assign.tolist()) != set(range(n)):
        raise ValueError("Empty supernode in assignment")
    x = np.concatenate([np.eye(dim, dtype=np.float32)[nodes[:, j]]
                        for j, dim in enumerate(atom_dims)], axis=1)
    sums = np.zeros((n, x.shape[1]), dtype=np.float32)
    np.add.at(sums, assign, x)
    mass = np.bincount(assign, minlength=n).astype(np.float32)
    x = sums / mass[:, None]
    bond_vec = np.concatenate([np.eye(dim, dtype=np.float32)[bonds[:, j]]
                               for j, dim in enumerate(bond_dims)], axis=1)
    mapped = assign[edges]
    keys = mapped[0] * n + mapped[1]
    bond_sum, counts = {}, {}
    for key, feat in zip(keys.tolist(), bond_vec):
        if key not in bond_sum:
            bond_sum[key] = feat.copy()
            counts[key] = 1
        else:
            bond_sum[key] += feat
            counts[key] += 1
    features = []
    for u, v in edge_index.T.tolist():
        key = int(u) * n + int(v)
        count = counts.get(key, 0)
        if not count:
            raise ValueError(f"Coarse edge ({u},{v}) has no underlying molecular bond")
        features.append(np.r_[bond_sum[key] / count, np.log2(1 + count)])
    edge_attr = np.asarray(features, dtype=np.float32).reshape(-1, sum(bond_dims) + 1)
    return Data(x=torch.from_numpy(x), edge_index=torch.as_tensor(edge_index, dtype=torch.long),
                edge_attr=torch.from_numpy(edge_attr),
                y=torch.as_tensor(original["labels"], dtype=torch.float32).reshape(1, 1))


def fit(a, method, dataset, original, coarse):
    import numpy as np
    import torch
    from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
    from torch import nn
    from torch_geometric.loader import DataLoader
    from torch_geometric.nn import GINEConv, global_mean_pool

    class Net(nn.Module):
        def __init__(self, node_dim, edge_dim):
            super().__init__()
            hidden = 64
            self.atom = nn.Linear(node_dim, hidden)
            self.bond = nn.Linear(edge_dim, hidden)
            self.conv = nn.ModuleList([GINEConv(nn.Sequential(nn.Linear(hidden, hidden),
                         nn.ReLU(), nn.Linear(hidden, hidden))) for _ in range(3)])
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))

        def forward(self, batch):
            x = self.atom(batch.x)
            e = self.bond(batch.edge_attr)
            for conv in self.conv:
                x = torch.relu(conv(x, batch.edge_index, e))
            return self.head(global_mean_pool(x, batch.batch)).view(-1)

    graph_data = {
        "train": [featurize(g, c) for g, c in zip(original["train"], coarse["train"])],
        "val": [featurize(g) for g in original["val"]],
        "test": [featurize(g) for g in original["test"]],
    }
    loaders = {s: DataLoader(g, batch_size=a.batch_size, shuffle=(s == "train"))
               for s, g in graph_data.items()}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Net(graph_data["train"][0].x.shape[1], graph_data["train"][0].edge_attr.shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    ytrain = np.array([int(g.y.item()) for g in graph_data["train"]])
    positive = int(ytrain.sum())
    weight = torch.tensor([(len(ytrain)-positive)/max(positive, 1)], device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
    out_dir = a.out / method / dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    best = -1.0
    stale = 0
    history = []

    def evaluate(split):
        model.eval()
        labels, probs = [], []
        with torch.no_grad():
            for batch in loaders[split]:
                batch = batch.to(device)
                probs.extend(torch.sigmoid(model(batch)).cpu().tolist())
                labels.extend(batch.y.view(-1).cpu().tolist())
        return {"ap": float(average_precision_score(labels, probs)),
                "auroc": float(roc_auc_score(labels, probs)) if len(set(labels)) == 2 else None,
                "f1": float(f1_score(labels, np.asarray(probs) >= 0.5, zero_division=0))}

    started = time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        losses = []
        for batch in loaders["train"]:
            batch = batch.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch), batch.y.view(-1))
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        val = evaluate("val")
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val": val})
        print(f"{method}/{dataset} epoch {epoch:03d} loss={np.mean(losses):.4f} val_AP={val['ap']:.4f}", flush=True)
        if val["ap"] > best + 1e-5:
            best, stale, best_epoch = val["ap"], 0, epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": val}, out_dir / "best.pt")
        else:
            stale += 1
        if stale >= a.patience:
            break
    checkpoint = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    result = {"method": method, "dataset": dataset, "train_representation": "coarsened",
              "validation_representation": "original", "test_representation": "original",
              "best_epoch": best_epoch, "validation": evaluate("val"),
              "test": evaluate("test"), "train_minutes": (time.time()-started)/60,
              "counts": {s: len(g) for s, g in graph_data.items()},
              "retain_ratio": a.retain_ratio, "seed": a.seed, "model": "GINE-3x64, no ProtT5"}
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    print("FINAL " + json.dumps(result), flush=True)


def main():
    a = args_parser()
    import numpy as np
    import torch
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    dataset, method = "CAMP", a.method
    source = a.cache_root / "input" / dataset
    original = {split: torch.load(source / f"{split}.pt", map_location="cpu", weights_only=False)
                for split in ("train", "val", "test")}
    checkpoint_path = a.cache_root / method / dataset / "train_checkpoint.pt"
    if checkpoint_path.is_file():
        train = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    else:
        checkpoint_path = checkpoint_path.parent / "coarsened_train_val.pt"
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        train = saved["train"]
    print(f"CACHE {method}: {checkpoint_path}", flush=True)
    if not isinstance(train, list) or len(train) != len(original["train"]) or not train:
        raise ValueError("Train checkpoint count differs from original cached train")
    for i, (g, c) in enumerate(zip(original["train"], train)):
        if g["hash"] != c.get("hash"):
            raise ValueError(f"Checkpoint identity mismatch at graph {i}")
        assign = np.asarray(c["assignments"]).reshape(-1)
        if len(assign) != len(g["node_feats"]) or assign.min() < 0:
            raise ValueError(f"Checkpoint assignment mismatch at graph {i}")
        if "labels" in c and not np.array_equal(np.asarray(c["labels"]), np.asarray(g["labels"])):
            raise ValueError(f"Checkpoint label mismatch at graph {i}")
    for split, graphs in original.items():
        if not graphs or {int(g["labels"][0]) for g in graphs} != {0, 1}:
            raise ValueError(f"Invalid {split} cache")
    featurize(original["train"][0], train[0])
    featurize(original["val"][0])
    featurize(original["test"][0])
    print(f"PREFLIGHT OK: reused {len(train)} coarsened train graphs; original val={len(original['val'])}, test={len(original['test'])}", flush=True)
    print("Model: GINE-3x64, no ProtT5. No coarsening will run.", flush=True)
    if a.preflight_only:
        return
    target = a.out / method / dataset
    if (target / "result.json").exists() or (target / "best.pt").exists():
        raise FileExistsError(f"Output already contains a run: {target}; choose a new --out")
    fit(a, method, dataset, original, {"train": train})


if __name__ == "__main__":
    main()
