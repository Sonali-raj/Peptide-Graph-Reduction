#!/usr/bin/env python3
"""CAMP atom-node selection: train selected, validate/test original.

Uses the five LRGB node-selection policies unchanged, with AMP molecular
features and binary labels. Run --stage preflight before --stage train.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
from torch import nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, GATConv, GINEConv, global_add_pool
from torch_geometric.transforms import AddRandomWalkPE

from run_amp_batch import featurize
from run_amp_two_models import GCN_RWSE, FrozenProtT5_GINE, frozen_prott5
from run_selection import METHODS, select


class GraphOnly(nn.Module):
    def __init__(self, model, node_dim, edge_dim, hidden=128, layers=4):
        super().__init__()
        self.model = model
        self.node = nn.Linear(node_dim, hidden)
        self.edge = nn.Linear(edge_dim, hidden)
        self.layers = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(layers):
            if model == "gat":
                conv = GATConv(hidden, hidden // 4, heads=4)
            elif model == "gine":
                conv = GINEConv(nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(),
                               nn.Linear(hidden, hidden)), edge_dim=hidden)
            else:
                raise ValueError(model)
            self.layers.append(conv)
            self.norms.append(nn.BatchNorm1d(hidden))
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(),
                                  nn.Linear(hidden, 1))

    def forward(self, g):
        x = self.node(g.x)
        e = self.edge(g.edge_attr) if self.model == "gine" else None
        for conv, norm in zip(self.layers, self.norms):
            z = conv(x, g.edge_index, e) if e is not None else conv(x, g.edge_index)
            x = x + F.relu(norm(z))
        summed = global_add_pool(x * g.node_mass, g.batch)
        mean = summed / global_add_pool(g.node_mass, g.batch).clamp_min(1)
        return self.head(torch.cat((mean, summed), -1)).view(-1)


def args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("select", "preflight", "train"), required=True)
    p.add_argument("--dataset", default="CAMP", choices=("CAMP",))
    p.add_argument("--methods", nargs="+", choices=METHODS,
                   default=list(METHODS))
    p.add_argument("--model", choices=("gcn_rwse", "gat", "gine", "prott5_gine"),
                   default="gcn_rwse")
    p.add_argument("--ratio", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--input-root", type=Path, default=Path("runs/amp_two_dataset_methods"))
    p.add_argument("--selection-root", type=Path, default=Path("runs/amp_node_selection"))
    p.add_argument("--out-root", type=Path, default=Path("runs/amp_node_selection_eval"))
    p.add_argument("--prot-model", default="Rostlab/prot_t5_xl_uniref50")
    a = p.parse_args()
    if not 0 < a.ratio <= 1 or min(a.epochs, a.patience, a.batch_size) < 1:
        p.error("Invalid ratio/epochs/patience/batch-size")
    return a


def load(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    return torch.load(path, map_location="cpu", weights_only=False)


def source(a):
    return {s: load(a.input_root / "input" / a.dataset / f"{s}.pt")
            for s in ("train", "val", "test")}


def selected_path(a, method):
    return a.selection_root / a.dataset / f"{method}_r{a.ratio:g}_s{a.seed}.pt"


def make_selections(a, fine):
    audit = []
    for method in a.methods:
        path = selected_path(a, method)
        if path.exists():
            saved = load(path)
            validate_selected(fine["train"], saved, method, a.ratio)
            print(f"SKIP existing {method}: {path}", flush=True)
            continue
        rows = []
        for i, g in enumerate(fine["train"]):
            n = len(g["node_feats"])
            chosen, stats = select(g, method, max(1, math.ceil(n*a.ratio)), a.seed)
            rows.append(chosen)
            audit.append(dict(method=method, index=i, nodes=n, kept=stats[1],
                              directed_edges=stats[2], kept_edges=stats[3],
                              components=stats[4]))
            if (i + 1) % 100 == 0:
                print(f"{method}: selected {i+1}/{len(fine['train'])} train", flush=True)
        validate_selected(fine["train"], rows, method, a.ratio)
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".tmp")
        torch.save(rows, temp)
        temp.replace(path)
        print(f"SAVED {method}: {path}", flush=True)
    if audit:
        path = a.selection_root / a.dataset / f"audit_r{a.ratio:g}_s{a.seed}.csv"
        with path.open("w", newline="") as out:
            w = csv.DictWriter(out, fieldnames=audit[0].keys())
            w.writeheader(); w.writerows(audit)


def validate_selected(fine, selected, method, ratio):
    if len(fine) != len(selected):
        raise ValueError(f"{method}: train count mismatch")
    for i, (g, h) in enumerate(zip(fine, selected)):
        n = len(g["node_feats"])
        ids = torch.as_tensor(h["selected_original_nodes"], dtype=torch.long)
        old_edges = torch.as_tensor(g["edge_index"], dtype=torch.long)
        remap = torch.full((n,), -1, dtype=torch.long)
        if (h["hash"] != g["hash"] or h["selection_method"] != method or
            len(ids) != max(1, math.ceil(n*ratio)) or len(ids.unique()) != len(ids) or
            ids.min() < 0 or ids.max() >= n or h["original_num_nodes"] != n):
            raise ValueError(f"{method}: selected nodes mismatch at {i}")
        remap[ids] = torch.arange(len(ids))
        mask = (remap[old_edges[0]] >= 0) & (remap[old_edges[1]] >= 0)
        if not (torch.equal(torch.as_tensor(h["node_feats"]), torch.as_tensor(g["node_feats"])[ids])
                and torch.equal(torch.as_tensor(h["edge_index"]), remap[old_edges[:, mask]])
                and torch.equal(torch.as_tensor(h["edge_attr"]), torch.as_tensor(g["edge_attr"])[mask])
                and np.array_equal(np.asarray(h["labels"]), np.asarray(g["labels"]))):
            raise ValueError(f"{method}: atom/bond/label mismatch at {i}")


def graph_data(g, model):
    data = featurize(g)
    data.node_mass = torch.ones((data.num_nodes, 1), dtype=torch.float32)
    if model == "gcn_rwse":
        data = AddRandomWalkPE(walk_length=20, attr_name="rwse")(data)
    return data


def data_sets(a, fine, method):
    picked = load(selected_path(a, method))
    validate_selected(fine["train"], picked, method, a.ratio)
    data = {"train": [graph_data(g, a.model) for g in picked],
            "val": [graph_data(g, a.model) for g in fine["val"]],
            "test": [graph_data(g, a.model) for g in fine["test"]]}
    n0 = sum(len(g["node_feats"]) for g in fine["train"])
    n1 = sum(g.num_nodes for g in data["train"])
    return data, {"original_train_nodes": n0, "selected_train_nodes": n1,
                  "actual_fraction": n1/n0, "counts": {s: len(v) for s,v in data.items()}}


def make_model(model, graph):
    if model == "gcn_rwse":
        return GCN_RWSE(graph.x.size(1))
    if model == "prott5_gine":
        return FrozenProtT5_GINE(graph.x.size(1), graph.edge_attr.size(1),
                                 graph.prot.size(1))
    return GraphOnly(model, graph.x.size(1), graph.edge_attr.size(1))


def evaluate(model, loader, device):
    model.eval()
    labels, probs = [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            labels.extend(batch.y.view(-1).cpu().tolist())
            probs.extend(torch.sigmoid(model(batch)).cpu().tolist())
    return {"ap": float(average_precision_score(labels, probs)),
            "auroc": float(roc_auc_score(labels, probs)) if len(set(labels)) == 2 else None,
            "f1_at_0_5": float(f1_score(labels, np.asarray(probs) >= .5, zero_division=0))}


def one_run(a, fine, method):
    path = a.out_root / a.dataset / a.model / method / f"r{a.ratio:g}_s{a.seed}"
    if (path / "result.json").exists():
        print(f"SKIP finished {path}", flush=True)
        return
    data, stats = data_sets(a, fine, method)
    if a.model == "prott5_gine":
        emb = frozen_prott5(a, a.dataset, fine)
        for split in data:
            for g, original in zip(data[split], fine[split]):
                g.prot = emb[original["sequence"]].view(1, -1)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_model(a.model, data["train"][0]).to(device)
    loaders = {s: DataLoader(rows, batch_size=a.batch_size, shuffle=(s == "train"))
               for s, rows in data.items()}
    y = np.array([int(g.y.item()) for g in data["train"]])
    positives = max(1, int(y.sum()))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(
        [(len(y) - positives)/positives], device=device))
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    path.mkdir(parents=True, exist_ok=True)
    best, stale, history, started = -1., 0, [], time.time()
    for epoch in range(1, a.epochs+1):
        model.train(); losses = []
        for batch in loaders["train"]:
            batch = batch.to(device)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch), batch.y.view(-1))
            loss.backward(); opt.step(); losses.append(float(loss.item()))
        val = evaluate(model, loaders["val"], device)
        history.append({"epoch": epoch, "loss": float(np.mean(losses)), "val": val})
        print(f"{method}/{a.model} epoch {epoch:03} val_AP={val['ap']:.4f}", flush=True)
        if val["ap"] > best + 1e-5:
            best, stale, best_epoch = val["ap"], 0, epoch
            torch.save({"model": model.state_dict(), "epoch": epoch}, path / "best.pt")
        else:
            stale += 1
        if stale >= a.patience: break
    model.load_state_dict(load(path / "best.pt")["model"])
    result = {"dataset": a.dataset, "method": method, "model": a.model,
              "ratio": a.ratio, "seed": a.seed, "best_epoch": best_epoch,
              "train_representation": "selected original atoms (induced subgraph)",
              "validation_representation": "original", "test_representation": "original",
              "stats": stats, "validation": evaluate(model, loaders["val"], device),
              "test": evaluate(model, loaders["test"], device),
              "training_minutes": (time.time()-started)/60}
    (path / "history.json").write_text(json.dumps(history, indent=2))
    (path / "result.json").write_text(json.dumps(result, indent=2))
    print("FINAL " + json.dumps(result), flush=True)


def preflight(a, fine):
    for method in a.methods:
        data, stats = data_sets(a, fine, method)
        sample = data["train"][0]
        if a.model == "prott5_gine":
            sample.prot = torch.zeros((1, 1024), dtype=torch.float32)
        model = make_model(a.model, sample).eval()
        with torch.no_grad():
            pred = model(next(iter(DataLoader([sample], batch_size=1))))
        if pred.numel() != 1 or not torch.isfinite(pred).all():
            raise ValueError(f"Bad forward pass: {method}/{a.model}")
        print(f"PREFLIGHT OK {method}/{a.model} {stats}", flush=True)


def main():
    a = args()
    fine = source(a)
    for split, graphs in fine.items():
        if {int(g["labels"][0]) for g in graphs} != {0, 1}:
            raise ValueError(f"Two classes required in {split}")
    if a.stage == "select": make_selections(a, fine)
    elif a.stage == "preflight": preflight(a, fine)
    else:
        for method in a.methods: one_run(a, fine, method)


if __name__ == "__main__":
    main()
