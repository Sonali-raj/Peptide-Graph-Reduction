#!/usr/bin/env python3
"""CAMP/YADAMP: four real coarseners, same small GINE classifier, original test.

Run from the prott5-gine environment. Requires the official SCAL, GW-KGC and
NOPE source trees already used by the LRGB adapters. See README.md.
"""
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
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-root", type=Path, default=Path("/home/sonali/coarsening_application/data/sAMPpred-GAT/datasets"))
    p.add_argument("--out", type=Path, default=Path("runs/amp_two_dataset_methods"))
    p.add_argument("--scal-root", type=Path, default=Path("/home/sonali/my_conda_project/Application/Coarsening/repositories/SCAL-original"))
    p.add_argument("--gw-root", type=Path, default=Path("/home/sonali/my_conda_project/Application/Coarsening/repositories/GW-Graph-Coarsening"))
    p.add_argument("--nope-root", type=Path, default=Path("/home/sonali/my_conda_project/Application/Coarsening/repositories/NOPE-main"))
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--retain-ratio", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--gpu-map", default="0,1,2,3", help="GPU IDs in SCAL,GW,NOPE,GB order")
    p.add_argument("--worker", choices=METHODS, help=argparse.SUPPRESS)
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--train-only", action="store_true",
                   help="coarsen training graphs only; validate on original graphs")
    a = p.parse_args()
    if not 0 < a.retain_ratio <= 1 or a.epochs < 1 or a.patience < 1:
        p.error("retain-ratio must be in (0,1], epochs and patience positive")
    return a


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def fasta(path):
    sequence = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if sequence:
                    yield "".join(sequence).upper()
                    sequence = []
            elif line:
                sequence.append(line)
        if sequence:
            yield "".join(sequence).upper()


def file_for(root, dataset, split, sign):
    if split == "test":
        base = root / "independent test datasets" / "other six"
        pattern = f"{dataset}_{'AMP' if sign else 'nonAMP'}.fasta"
    else:
        base = root / "train datasets" / dataset
        pattern = f"{dataset}_{split}_{'positive' if sign else 'negative'}.fasta"
    path = base / pattern
    if not path.is_file():
        raise FileNotFoundError(f"Required split file is missing: {path}")
    return path


def collect_splits(root, dataset):
    splits = {}
    input_audit = {}
    for split in ("train", "val", "test"):
        rows = []
        for label in (0, 1):
            for seq in fasta(file_for(root, dataset, split, label)):
                rows.append((seq, label))
        if not rows or {y for _, y in rows} != {0, 1}:
            raise ValueError(f"{dataset}/{split}: need both positive and negative sequences")
        unique = {}
        conflicting = set()
        for seq, label in rows:
            if seq in unique and unique[seq] != label:
                conflicting.add(seq)
            unique[seq] = label
        if split == "test" and conflicting:
            raise ValueError(f"{dataset}/test: {len(conflicting)} contradictory test labels; test set needs manual review")
        # An identical sequence cannot have both labels in a binary benchmark.
        # Discard every such sequence rather than assigning whichever label was
        # parsed last; make the exclusion visible in the run manifest.
        splits[split] = [(seq, label) for seq, label in unique.items()
                         if seq not in conflicting]
        input_audit[split] = {"fasta_rows": len(rows),
                              "conflicting_sequences_excluded": len(conflicting),
                              "conflicting_sequences_sha256": [hashlib.sha256(s.encode()).hexdigest()
                                                               for s in sorted(conflicting)]}
        if {label for _, label in splits[split]} != {0, 1}:
            raise ValueError(f"{dataset}/{split}: removing ambiguous sequences left fewer than two classes")
    # Keep the independent test set intact. Remove matching sequences from the
    # fitting splits, then remove train/val overlaps from validation. This
    # prevents exact-sequence leakage while preserving the original test labels.
    test_seqs = {seq for seq, _ in splits["test"]}
    for split in ("train", "val"):
        shared = {seq for seq, _ in splits[split]} & test_seqs
        splits[split] = [(seq, label) for seq, label in splits[split]
                         if seq not in shared]
        input_audit[split]["test_overlap_excluded"] = len(shared)
        input_audit[split]["test_overlap_sha256"] = [hashlib.sha256(s.encode()).hexdigest()
                                                     for s in sorted(shared)]
    train_seqs = {seq for seq, _ in splits["train"]}
    shared = {seq for seq, _ in splits["val"]} & train_seqs
    splits["val"] = [(seq, label) for seq, label in splits["val"]
                     if seq not in shared]
    input_audit["val"]["train_overlap_excluded"] = len(shared)
    input_audit["val"]["train_overlap_sha256"] = [hashlib.sha256(s.encode()).hexdigest()
                                                  for s in sorted(shared)]
    for split in ("train", "val", "test"):
        if {label for _, label in splits[split]} != {0, 1}:
            raise ValueError(f"{dataset}/{split}: overlap removal left fewer than two classes")
    return splits, input_audit


def atomic_save(obj, path):
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def make_graph(seq, label, dataset, split, index):
    import numpy as np
    from rdkit import Chem
    from ogb.utils.features import atom_to_feature_vector, bond_to_feature_vector

    mol = Chem.MolFromFASTA(seq)
    if mol is None or mol.GetNumAtoms() < 2:
        return None
    atom = np.asarray([atom_to_feature_vector(a) for a in mol.GetAtoms()], dtype=np.int64)
    edges, bonds = [], []
    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        vector = bond_to_feature_vector(bond)
        edges.extend(((u, v), (v, u)))
        bonds.extend((vector, vector))
    if not edges:
        return None
    digest = hashlib.sha256(f"{dataset}/{split}/{index}/{seq}".encode()).hexdigest()
    return {"node_feats": atom, "edge_index": np.asarray(edges, dtype=np.int64).T,
            "edge_attr": np.asarray(bonds, dtype=np.int64),
            "labels": np.asarray([label], dtype=np.float32), "hash": digest,
            "sequence": seq, "dataset": dataset, "split": split, "local_index": index}


def prepare_dataset(a, dataset):
    import torch
    cache = a.out / "input" / dataset
    manifest = cache / "manifest.json"
    splits, input_audit = collect_splits(a.data_root, dataset)
    report = {"dataset": dataset, "source": str(a.data_root),
              "input_audit": input_audit, "splits": {}}
    for split, rows in splits.items():
        target = cache / f"{split}.pt"
        graphs = []
        excluded = []
        for i, (seq, label) in enumerate(rows):
            if not seq or any(c not in "ACDEFGHIKLMNPQRSTVWY" for c in seq):
                excluded.append({"index": i, "reason": "nonstandard residue"})
                continue
            try:
                graph = make_graph(seq, label, dataset, split, i)
            except Exception as exc:
                excluded.append({"index": i, "reason": f"conversion error: {exc}"})
                continue
            if graph is None:
                excluded.append({"index": i, "reason": "RDKit could not build molecular graph"})
            else:
                graphs.append(graph)
        if {int(g["labels"][0]) for g in graphs} != {0, 1}:
            raise ValueError(f"{dataset}/{split}: graph conversion removed a class")
        atomic_save(graphs, target)
        report["splits"][split] = {"source_rows": len(rows), "graphs": len(graphs),
                                     "excluded": excluded, "path": str(target)}
    cache.mkdir(parents=True, exist_ok=True)
    manifest.write_text(json.dumps(report, indent=2))
    print(f"INPUT {dataset}: " + ", ".join(
        f"{s}={v['graphs']} (ambiguous excluded={input_audit[s]['conflicting_sequences_excluded']}, "
        f"test overlap excluded={input_audit[s].get('test_overlap_excluded', 0)}, "
        f"train overlap excluded={input_audit[s].get('train_overlap_excluded', 0)})"
        for s, v in report["splits"].items()), flush=True)
    return report


def source_module(method, a):
    if method == "nope":
        path = a.nope_root / "lrgb_integration" / "coarsen_lrgb_nope.py"
        if not path.is_file():
            raise FileNotFoundError(f"NOPE repository adapter missing: {path}")
        return load_module("nope_amp_adapter", path)
    name = {"scal_vn": "coarsen_lrgb_scal_vn.py",
            "gw_kgc": "coarsen_lrgb_gw_kgc.py",
            "gb_cgnn": "coarsen_lrgb_gbcgnn.py"}[method]
    return load_module("amp_" + method, HERE / "adapters" / name)


def coarsen_one(method, module, backend, graph, a):
    import torch
    from torch_geometric.data import Data
    from types import SimpleNamespace
    source = Path(f"{graph['dataset']}/{graph['split']}/{graph['hash']}.pt")
    if method == "scal_vn":
        return module.make_coarse_graph(graph, source, "SCAL_VN_AMP", a.retain_ratio, 10, 11, backend)[0]
    if method == "gw_kgc":
        opts = SimpleNamespace(min_coarse_nodes=5, retain_ratio=a.retain_ratio,
                               normalized_signless=True, node_weighting="uniform",
                               seed=a.seed, n_init=10, tag="GW_KGC_AMP")
        return module.make_coarse_graph(graph, source, opts, backend)[0]
    if method == "gb_cgnn":
        opts = SimpleNamespace(retain_ratio=a.retain_ratio, target_policy="exact",
                               seed=a.seed, tag="GB_CGNN_AMP")
        return module.make_coarse_graph(graph, source, opts)[0]
    data = Data(x=torch.as_tensor(graph["node_feats"], dtype=torch.long),
                edge_index=torch.as_tensor(graph["edge_index"], dtype=torch.long),
                edge_attr=torch.as_tensor(graph["edge_attr"], dtype=torch.long),
                y=torch.as_tensor(graph["labels"]).view(1, 1))
    out = module.coarsen_graph(data, a.retain_ratio, False)
    return {"assignments": out.cluster.cpu().numpy(),
            "edge_index": out.edge_index.cpu().numpy(), "hash": graph["hash"],
            "labels": graph["labels"], "source_num_nodes": int(data.num_nodes)}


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
        # Contraction can turn a real intracluster molecular bond into a
        # coarse self-loop (notably GW-KGC). Its bond composition is needed
        # whenever the coarsener retains that loop.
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


def build_coarse(a, dataset, method, original):
    import torch
    path = a.out / method / dataset / "coarsened_train_val.pt"
    splits = ("train",) if a.train_only else ("train", "val")
    if path.exists():
        saved = torch.load(path, map_location="cpu", weights_only=False)
        if all(s in saved and len(saved[s]) == len(original[s]) for s in splits):
            return {s: saved[s] for s in splits}
        raise ValueError(f"Incomplete coarsening cache: {path}")
    module = source_module(method, a)
    backend = None
    if method == "scal_vn":
        backend = module.load_scal_coarsener(a.scal_root)
    elif method == "gw_kgc":
        backend = module.load_official_kgc(a.gw_root)
    saved = {s: [] for s in splits}
    for split in splits:
        checkpoint = path.parent / f"{split}_checkpoint.pt"
        if checkpoint.exists():
            resumed = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if len(resumed) != len(original[split]) or any(
                g["hash"] != fine["hash"] for g, fine in zip(resumed, original[split])
            ):
                raise ValueError(f"Invalid coarsening checkpoint: {checkpoint}")
            saved[split] = resumed
            print(f"{dataset}/{method}: reused {len(resumed)} {split} graphs", flush=True)
            continue
        for index, graph in enumerate(original[split]):
            coarsened = coarsen_one(method, module, backend, graph, a)
            if coarsened["hash"] != graph["hash"] or not (1 <= int(np_nodes(coarsened)) <= len(graph["node_feats"])):
                raise ValueError(f"Identity/node-count mismatch: {dataset}/{method}/{split}/{index}")
            saved[split].append(coarsened)
            if (index + 1) % 50 == 0:
                print(f"{dataset}/{method}: coarsened {index+1}/{len(original[split])} {split}", flush=True)
        atomic_save(saved[split], checkpoint)
    atomic_save(saved, path)
    return saved


def np_nodes(graph):
    return max(int(graph["assignments"].max()) + 1, 1)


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

    graph_data = {s: [featurize(g, None if coarse is None or s == "test" or (s == "val" and a.train_only) else coarse[s][i])
                      for i, g in enumerate(original[s])]
                  for s in ("train", "val", "test")}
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
    result = {"method": method, "dataset": dataset,
              "train_representation": "original" if coarse is None else "coarsened",
              "validation_representation": "original" if coarse is None or a.train_only else "coarsened",
              "test_representation": "original",
              "best_epoch": best_epoch, "validation": evaluate("val"),
              "test": evaluate("test"), "train_minutes": (time.time()-started)/60,
              "counts": {s: len(g) for s, g in graph_data.items()},
              "retain_ratio": 1.0 if coarse is None else a.retain_ratio,
              "seed": a.seed, "model": "GINE-3x64, no ProtT5"}
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    (out_dir / "result.json").write_text(json.dumps(result, indent=2))
    print("FINAL " + json.dumps(result), flush=True)


def worker(a):
    import numpy as np
    import torch
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    for dataset in DATASETS:
        result_file = a.out / a.worker / dataset / "result.json"
        if result_file.exists():
            print(f"SKIP completed {a.worker}/{dataset}: {result_file}", flush=True)
            continue
        try:
            input_dir = a.out / "input" / dataset
            original = {s: torch.load(input_dir / f"{s}.pt", map_location="cpu", weights_only=False)
                        for s in ("train", "val", "test")}
            coarse = build_coarse(a, dataset, a.worker, original)
            fit(a, a.worker, dataset, original, coarse)
        except Exception:
            error_file = a.out / a.worker / dataset / "error.txt"
            error_file.parent.mkdir(parents=True, exist_ok=True)
            error_file.write_text(traceback.format_exc())
            print(f"FAILED {a.worker}/{dataset}: {error_file}", flush=True)
            traceback.print_exc()
            # Continue to second dataset so one failure does not waste a GPU.


def launch(a):
    gpu_ids = [s.strip() for s in a.gpu_map.split(",")]
    if len(gpu_ids) != 4 or len(set(gpu_ids)) != 4 or not all(s.isdigit() for s in gpu_ids):
        raise ValueError("--gpu-map needs four distinct GPU IDs, e.g. 0,1,2,3")
    for dataset in DATASETS:
        prepare_dataset(a, dataset)
    # Fail before launching anything if a method's official implementation is absent.
    import torch
    for method in METHODS:
        module = source_module(method, a)
        backend = None
        if method == "scal_vn":
            backend = module.load_scal_coarsener(a.scal_root)
        elif method == "gw_kgc":
            backend = module.load_official_kgc(a.gw_root)
        for dataset in DATASETS:
            first = torch.load(a.out / "input" / dataset / "train.pt",
                               map_location="cpu", weights_only=False)[0]
            sample = coarsen_one(method, module, backend, first, a)
            featurize(first, sample)
            print(f"PREFLIGHT {method}/{dataset}: sample graph coarsened and encoded", flush=True)
    if a.preflight_only:
        return
    a.out.mkdir(parents=True, exist_ok=True)
    processes = []
    for method, gpu in zip(METHODS, gpu_ids):
        log = a.out / f"{method}.log"
        cmd = [sys.executable, "-u", str(Path(__file__).resolve()), "--worker", method,
               "--data-root", str(a.data_root), "--out", str(a.out.resolve()),
               "--scal-root", str(a.scal_root), "--gw-root", str(a.gw_root),
               "--nope-root", str(a.nope_root), "--epochs", str(a.epochs),
               "--patience", str(a.patience), "--batch-size", str(a.batch_size),
               "--retain-ratio", str(a.retain_ratio), "--seed", str(a.seed)]
        if a.train_only:
            cmd.append("--train-only")
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = gpu
        with log.open("a") as stream:
            process = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT,
                                       env=env, start_new_session=True)
        processes.append({"method": method, "physical_gpu": gpu,
                          "pid": process.pid, "log": str(log.resolve())})
    (a.out / "workers.json").write_text(json.dumps(processes, indent=2))
    print(json.dumps(processes, indent=2), flush=True)
    print("Started four detached workers; check logs and per-dataset result.json or error.txt.", flush=True)


if __name__ == "__main__":
    opts = args_parser()
    if opts.worker:
        worker(opts)
    else:
        launch(opts)
