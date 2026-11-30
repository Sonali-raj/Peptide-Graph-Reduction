#!/usr/bin/env python3
"""Binary CAMP/YADAMP: GCN+20-step RWSE or frozen ProtT5+GINE.

Reuses the molecular graphs and completed coarsening caches from run_amp_batch.
All settings validate and test on original graphs. SCAL/GW r0.4 hybrids append
10% original TRAINING GRAPH COPIES, matching the earlier LRGB aligned trainer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch import nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, GINEConv, global_add_pool
from torch_geometric.transforms import AddRandomWalkPE

from run_amp_batch import featurize


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", choices=("gcn_rwse", "prott5_gine"), required=True)
    p.add_argument("--setting", choices=("original", "r0p5", "scal_r0p4_mix0p1", "gw_r0p4_mix0p1"), required=True)
    p.add_argument("--methods", nargs="+", choices=("scal_vn", "nope", "gw_kgc", "gb_cgnn"), default=["scal_vn", "nope"])
    p.add_argument("--datasets", nargs="+", choices=("CAMP", "YADAMP"), default=["CAMP", "YADAMP"])
    p.add_argument("--input-root", type=Path, default=Path("runs/amp_two_dataset_methods"))
    p.add_argument("--r04-root", type=Path, default=Path("runs/amp_scal_r0p4"))
    p.add_argument("--gw-r04-root", type=Path, default=Path("runs/amp_gw_r0p4"))
    p.add_argument("--out-root", type=Path, default=Path("runs/amp_two_models"))
    p.add_argument("--prot-model", default="Rostlab/prot_t5_xl_uniref50")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--preflight-only", action="store_true",
                   help="Check cache alignment and one model forward pass without training or ProtT5 loading")
    a = p.parse_args()
    if a.setting == "scal_r0p4_mix0p1" and a.methods != ["scal_vn"]:
        p.error("--setting scal_r0p4_mix0p1 requires --methods scal_vn")
    if a.setting == "gw_r0p4_mix0p1" and a.methods != ["gw_kgc"]:
        p.error("--setting gw_r0p4_mix0p1 requires --methods gw_kgc")
    if min(a.epochs, a.patience, a.batch_size) <= 0:
        p.error("epochs, patience and batch-size must be positive")
    return a


def torch_load(path):
    if not path.is_file():
        raise FileNotFoundError(f"Required cache missing: {path}")
    return torch.load(path, map_location="cpu", weights_only=False)


def coarse_root(a):
    if a.setting == "scal_r0p4_mix0p1":
        return a.r04_root
    if a.setting == "gw_r0p4_mix0p1":
        return a.gw_r04_root
    return a.input_root


def is_mixed(a):
    return a.setting in ("scal_r0p4_mix0p1", "gw_r0p4_mix0p1")


def prepare_graph(fine, coarse, model):
    data = featurize(fine, coarse)
    if coarse is None:
        mass = np.ones(len(fine["node_feats"]), dtype=np.float32)
    else:
        assign = np.asarray(coarse["assignments"], dtype=np.int64)
        if coarse["hash"] != fine["hash"] or len(assign) != len(fine["node_feats"]):
            raise ValueError("Coarsening cache/sample mismatch")
        mass = np.bincount(assign, minlength=data.num_nodes).astype(np.float32)
    if np.any(mass <= 0):
        raise ValueError("Empty coarse supernode")
    data.node_mass = torch.from_numpy(mass[:, None])
    if model == "gcn_rwse":
        data = AddRandomWalkPE(walk_length=20, attr_name="rwse")(data)
    return data


def graph_sets(a, dataset, method):
    fine = {s: torch_load(a.input_root / "input" / dataset / f"{s}.pt")
            for s in ("train", "val", "test")}
    if a.setting == "original":
        coarse = None
    else:
        root = coarse_root(a)
        coarse = torch_load(root / method / dataset / "coarsened_train_val.pt")
        if len(coarse["train"]) != len(fine["train"]):
            raise ValueError("Train coarsening cache is incomplete or misaligned")
    train = [prepare_graph(g, None if coarse is None else coarse["train"][i], a.model)
             for i, g in enumerate(fine["train"])]
    mixed_indices = []
    if is_mixed(a):
        count = max(1, round(0.1 * len(fine["train"])))
        mixed_indices = np.sort(np.random.default_rng(a.seed).choice(
            len(fine["train"]), size=count, replace=False)).tolist()
        train.extend(prepare_graph(fine["train"][int(i)], None, a.model)
                     for i in mixed_indices)
    # The same target-domain validation and test sets for every new run.
    val = [prepare_graph(g, None, a.model) for g in fine["val"]]
    test = [prepare_graph(g, None, a.model) for g in fine["test"]]
    stats = {
        "original_train_graphs": len(fine["train"]),
        "mixed_original_copies": len(mixed_indices),
        "mixed_original_indices_sha256": hashlib.sha256(
            json.dumps(mixed_indices).encode()).hexdigest() if mixed_indices else None,
        "original_train_nodes": sum(len(g["node_feats"]) for g in fine["train"]),
        "actual_train_nodes": sum(g.num_nodes for g in train),
        "train_graphs_after_mix": len(train),
        "validation_graphs": len(val), "test_graphs": len(test),
    }
    stats["actual_train_node_fraction"] = stats["actual_train_nodes"] / stats["original_train_nodes"]
    print(f"INPUT {method}/{dataset}/{a.setting}: {stats}", flush=True)
    return {"train": train, "val": val, "test": test}, fine, stats


def sequence_digest(fine, model_name):
    h = hashlib.sha256(model_name.encode())
    for split in ("train", "val", "test"):
        for g in fine[split]:
            h.update(f"{split}\t{g['hash']}\t{g['sequence']}\n".encode())
    return h.hexdigest()


def frozen_prott5(a, dataset, fine):
    digest = sequence_digest(fine, a.prot_model)
    cache = a.out_root / "cache" / f"{dataset}_prott5.pt"
    if cache.exists():
        saved = torch_load(cache)
        if saved.get("digest") == digest and saved.get("model") == a.prot_model:
            print(f"Reusing frozen ProtT5 cache: {cache}", flush=True)
            return saved["vectors"]
    from transformers import T5EncoderModel, T5Tokenizer
    ordered = list(dict.fromkeys(g["sequence"] for split in ("train", "val", "test")
                                 for g in fine[split]))
    tokenizer = T5Tokenizer.from_pretrained(a.prot_model, do_lower_case=False)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    encoder = T5EncoderModel.from_pretrained(
        a.prot_model, torch_dtype=dtype, low_cpu_mem_usage=True).to(device).eval()
    vectors = {}
    with torch.no_grad():
        for i, seq in enumerate(ordered):
            if len(seq) > 1022:
                raise ValueError(f"ProtT5 sequence length >1022: index {i}, length {len(seq)}")
            tokens = tokenizer(" ".join(seq), return_tensors="pt")
            tokens = {k: v.to(device) for k, v in tokens.items()}
            hidden = encoder(**tokens).last_hidden_state[0]
            length = int(tokens["attention_mask"].sum())
            vectors[seq] = hidden[:length - 1].float().mean(dim=0).cpu()
            if (i + 1) % 100 == 0:
                print(f"ProtT5 {dataset}: cached {i+1}/{len(ordered)} unique sequences", flush=True)
    del encoder
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"digest": digest, "model": a.prot_model, "vectors": vectors}, cache)
    print(f"Saved frozen ProtT5 cache: {cache}", flush=True)
    return vectors


class GCN_RWSE(nn.Module):
    def __init__(self, node_dim):
        super().__init__()
        h = 235
        self.enc = nn.Linear(node_dim + 20, h)
        self.convs = nn.ModuleList(GCNConv(h, h) for _ in range(6))
        self.norms = nn.ModuleList(nn.BatchNorm1d(h) for _ in range(6))
        self.head = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Dropout(0.1),
                                  nn.Linear(h, h // 2), nn.GELU(), nn.Linear(h // 2, 1))

    def forward(self, g):
        x = self.enc(torch.cat((g.x, g.rwse), dim=1))
        for conv, norm in zip(self.convs, self.norms):
            x = x + F.dropout(F.gelu(norm(conv(x, g.edge_index))), 0.1, self.training)
        mass = g.node_mass
        mean = global_add_pool(x * mass, g.batch) / global_add_pool(mass, g.batch).clamp_min(1)
        return self.head(mean).view(-1)


class FrozenProtT5_GINE(nn.Module):
    def __init__(self, node_dim, edge_dim, prot_dim):
        super().__init__()
        h = 128
        self.node = nn.Sequential(nn.Linear(node_dim, h), nn.LayerNorm(h), nn.ReLU())
        self.edge = nn.Linear(edge_dim, h)
        self.convs = nn.ModuleList(GINEConv(nn.Sequential(
            nn.Linear(h, 2*h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(2*h, h)),
            edge_dim=h) for _ in range(6))
        self.norms = nn.ModuleList(nn.BatchNorm1d(h) for _ in range(6))
        self.prot = nn.Sequential(nn.LayerNorm(prot_dim), nn.Linear(prot_dim, h),
                                  nn.ReLU(), nn.Dropout(0.2))
        self.head = nn.Sequential(nn.Linear(3*h, 2*h), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(2*h, h), nn.ReLU(), nn.Dropout(0.2),
                                  nn.Linear(h, 1))

    def forward(self, g):
        x, e = self.node(g.x), self.edge(g.edge_attr)
        for conv, norm in zip(self.convs, self.norms):
            x = x + F.dropout(F.relu(norm(conv(x, g.edge_index, e))), 0.2, self.training)
        mass = g.node_mass
        summed = global_add_pool(x * mass, g.batch)
        mean = summed / global_add_pool(mass, g.batch).clamp_min(1)
        return self.head(torch.cat((mean, summed, self.prot(g.prot)), dim=-1)).view(-1)


def run_one(a, dataset, method):
    output = a.out_root / a.model / a.setting / method / dataset
    if (output / "result.json").exists():
        print(f"SKIP completed: {output}", flush=True)
        return
    graphs, fine, stats = graph_sets(a, dataset, method)
    if a.model == "prott5_gine":
        embeddings = frozen_prott5(a, dataset, fine)
        for split, rows in graphs.items():
            indices = list(range(len(fine[split])))
            if split == "train" and is_mixed(a):
                count = max(1, round(0.1 * len(fine["train"])))
                indices += np.sort(np.random.default_rng(a.seed).choice(
                    len(fine["train"]), size=count, replace=False)).tolist()
            for graph, index in zip(rows, indices):
                graph.prot = embeddings[fine[split][int(index)]["sequence"]].view(1, -1)
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = (GCN_RWSE(graphs["train"][0].x.size(1)) if a.model == "gcn_rwse" else
             FrozenProtT5_GINE(graphs["train"][0].x.size(1),
                                graphs["train"][0].edge_attr.size(1),
                                graphs["train"][0].prot.size(1))).to(device)
    loaders = {s: DataLoader(rows, batch_size=a.batch_size, shuffle=(s == "train"))
               for s, rows in graphs.items()}
    ytrain = np.asarray([int(g.y.item()) for g in graphs["train"]])
    pos = max(int(ytrain.sum()), 1)
    weight = torch.tensor([(len(ytrain)-pos)/pos], dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)

    def evaluate(split):
        model.eval()
        labels, scores = [], []
        with torch.no_grad():
            for batch in loaders[split]:
                batch = batch.to(device)
                labels.extend(batch.y.view(-1).cpu().tolist())
                scores.extend(torch.sigmoid(model(batch)).cpu().tolist())
        return {"ap": float(average_precision_score(labels, scores)),
                "auroc": float(roc_auc_score(labels, scores)) if len(set(labels)) == 2 else None,
                "f1_at_0_5": float(f1_score(labels, np.asarray(scores) >= .5, zero_division=0)),
                "positive_fraction": float(np.mean(labels))}

    output.mkdir(parents=True, exist_ok=True)
    started, best, stale, history = time.time(), -1.0, 0, []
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
        print(f"{a.model}/{a.setting}/{method}/{dataset} epoch {epoch:03d} "
              f"loss={np.mean(losses):.4f} val_AP={val['ap']:.4f}", flush=True)
        if val["ap"] > best + 1e-5:
            best, stale, best_epoch = val["ap"], 0, epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": val}, output / "best.pt")
        else:
            stale += 1
        if stale >= a.patience: break
    model.load_state_dict(torch_load(output / "best.pt")["model"])
    result = {"model": a.model, "method": method, "dataset": dataset, "setting": a.setting,
              "seed": a.seed, "best_epoch": best_epoch, "train_representation":
              "original" if a.setting == "original" else "coarsened" +
              (" + 10% original graph copies" if is_mixed(a) else ""),
              "validation_representation": "original", "test_representation": "original",
              "stats": stats, "validation": evaluate("val"), "test": evaluate("test"),
              "training_minutes": (time.time()-started)/60,
              "epochs": a.epochs, "patience": a.patience, "batch_size": a.batch_size}
    (output / "history.json").write_text(json.dumps(history, indent=2))
    (output / "result.json").write_text(json.dumps(result, indent=2))
    print("FINAL " + json.dumps(result), flush=True)


def preflight(a, dataset, method):
    fine = {s: torch_load(a.input_root / "input" / dataset / f"{s}.pt")
            for s in ("train", "val", "test")}
    for split, graphs in fine.items():
        if {int(g["labels"][0]) for g in graphs} != {0, 1}:
            raise ValueError(f"{dataset}/{split}: two classes required")
    coarse = None
    if a.setting != "original":
        root = coarse_root(a)
        coarse = torch_load(root / method / dataset / "coarsened_train_val.pt")
        for split in ("train", "val"):
            if len(coarse[split]) != len(fine[split]):
                raise ValueError(f"{method}/{dataset}/{split}: coarse cache count mismatch")
            for i, (src, dest) in enumerate(zip(fine[split], coarse[split])):
                if src["hash"] != dest["hash"]:
                    raise ValueError(f"{method}/{dataset}/{split}/{i}: hash mismatch")
    sample = fine["train"][0]
    reduced = None if coarse is None else coarse["train"][0]
    graph = prepare_graph(sample, reduced, a.model)
    if a.model == "prott5_gine":
        graph.prot = torch.zeros((1, 1024), dtype=torch.float32)
        model = FrozenProtT5_GINE(graph.x.size(1), graph.edge_attr.size(1), 1024)
    else:
        model = GCN_RWSE(graph.x.size(1))
    model.eval()
    with torch.no_grad():
        score = model(next(iter(DataLoader([graph], batch_size=1))))
    if score.numel() != 1 or not torch.isfinite(score).all():
        raise RuntimeError("Sample forward pass returned an invalid score")
    print(f"PREFLIGHT OK {a.model}/{a.setting}/{method}/{dataset}: "
          f"train={len(fine['train'])}, val={len(fine['val'])}, "
          f"test={len(fine['test'])}, sample_nodes={graph.num_nodes}", flush=True)


def main():
    a = arguments()
    for dataset in a.datasets:
        for method in (["original"] if a.setting == "original" else a.methods):
            if a.preflight_only:
                preflight(a, dataset, method)
            else:
                run_one(a, dataset, method)


if __name__ == "__main__":
    main()
