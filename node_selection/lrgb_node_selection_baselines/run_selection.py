#!/usr/bin/env python3
"""Five transparent, untrained induced-subgraph selection baselines for LRGB.

These are NOT implementations of learned TopK/SAGPool/GSAPool papers.
Selected vertices correspond exactly to original atoms. Only existing bonds
between selected atoms are retained. Fold1 is the default training split;
validation and test should remain ORIGINAL for downstream model selection.
"""
import argparse
import csv
import hashlib
import io
import math
import random
import time
import zipfile
from pathlib import Path

import networkx as nx
import torch

METHODS = ("random", "degree", "pagerank", "kcore", "betweenness")


def records(args):
    if args.sample_zip:
        with zipfile.ZipFile(args.sample_zip) as z:
            for name in sorted(z.namelist()):
                if name.endswith(".pt") and any(name.startswith(f"{fold}_") for fold in args.folds):
                    yield Path(name).name, torch.load(io.BytesIO(z.read(name)), map_location="cpu", weights_only=False)
    else:
        for fold in args.folds:
            for path in sorted((Path(args.data_dir) / f"graphs_{fold}").glob("*.pt")):
                yield path.name, torch.load(path, map_location="cpu", weights_only=False)


def select(graph, method, k, seed):
    n = len(graph["node_feats"])
    index = torch.as_tensor(graph["edge_index"], dtype=torch.long)
    if index.ndim != 2 or index.shape[0] != 2 or (index.numel() and (index.min() < 0 or index.max() >= n)):
        raise ValueError("Invalid edge_index or node count")
    g = nx.Graph()
    g.add_nodes_from(range(n))
    g.add_edges_from((int(u), int(v)) for u, v in index.t().tolist() if u != v)
    if method == "random":
        key = int.from_bytes(hashlib.sha256(f"{seed}:{graph.get('hash', n)}".encode()).digest()[:8], "big")
        kept = sorted(random.Random(key).sample(range(n), k))
    else:
        if method == "degree":
            score = dict(g.degree())
        elif method == "pagerank":
            score = nx.pagerank(g, alpha=0.85, max_iter=200)
        elif method == "kcore":
            score = nx.core_number(g)
        elif method == "betweenness":
            score = nx.betweenness_centrality(g, k=min(n, 32), seed=seed) if n > 1 else {0: 0.0}
        else:
            raise ValueError(method)
        # Degree resolves equal scores deterministically; original index breaks remaining ties.
        kept = sorted(sorted(range(n), key=lambda u: (-score[u], -g.degree(u), u))[:k])
    remap = torch.full((n,), -1, dtype=torch.long)
    remap[kept] = torch.arange(k)
    edge_mask = (remap[index[0]] >= 0) & (remap[index[1]] >= 0)
    new_index = remap[index[:, edge_mask]]
    original = torch.as_tensor(graph["node_feats"])
    result = dict(graph)
    result["node_feats"] = original[kept].clone()
    result["edge_index"] = new_index
    # Keep any per-node/per-directed-edge tensor aligned. Other metadata is copied untouched.
    for field in ("edge_attr", "edge_feats", "bond_feats", "bond_features"):
        if field in graph and graph[field] is not None:
            val = torch.as_tensor(graph[field])
            if val.shape[0] != index.shape[1]:
                raise ValueError(f"{field} length {val.shape[0]} != directed edges {index.shape[1]}")
            result[field] = val[edge_mask].clone()
    for field in ("node_mass", "atom_map"):
        if field in graph and graph[field] is not None:
            val = torch.as_tensor(graph[field])
            if val.shape[0] == n:
                result[field] = val[kept].clone()
    result["selected_original_nodes"] = torch.tensor(kept, dtype=torch.long)
    result["original_num_nodes"] = n
    result["original_num_directed_edges"] = index.shape[1]
    result["selection_method"] = method
    induced = g.subgraph(kept)
    components = nx.number_connected_components(induced)
    return result, (n, k, index.shape[1], new_index.shape[1], components)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--data-dir", help="Directory containing graphs_Fold1/")
    src.add_argument("--sample-zip", help="Uploaded three-graph sample ZIP")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--ratio", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--folds", nargs="+", choices=("Fold1", "Fold2", "Test"), default=["Fold1"])
    p.add_argument("--limit", type=int, default=0)
    args = p.parse_args()
    if not 0 < args.ratio <= 1:
        p.error("--ratio must lie in (0,1]")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, (name, graph) in enumerate(records(args)):
        if args.limit and i >= args.limit:
            break
        if not isinstance(graph, dict) or "node_feats" not in graph or "edge_index" not in graph:
            raise ValueError(f"Unexpected graph format: {name}")
        n = len(graph["node_feats"])
        k = max(1, min(n, math.ceil(n * args.ratio)))
        for method in METHODS:
            t0 = time.perf_counter()
            reduced, counts = select(graph, method, k, args.seed)
            destination = out / method
            destination.mkdir(exist_ok=True)
            torch.save(reduced, destination / name)
            loaded = torch.load(destination / name, map_location="cpu", weights_only=False)
            assert len(loaded["node_feats"]) == k and loaded["edge_index"].shape[1] == counts[3]
            a, b, c, d, components = counts
            rows.append(dict(graph=name, method=method, original_nodes=a, kept_nodes=b,
                             original_directed_edges=c, kept_directed_edges=d,
                             node_ratio=b / a, edge_ratio=(d / c if c else float("nan")),
                             components=components, seconds=time.perf_counter() - t0))
    if not rows:
        raise ValueError("No graph files found; verify --data-dir, --folds, or --sample-zip")
    with (out / "per_graph.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print("method graphs nodes(original/kept) edges_directed(original/kept) node_ratio edge_ratio disconnected")
    for method in METHODS:
        rr = [r for r in rows if r["method"] == method]
        n0, n1 = sum(r["original_nodes"] for r in rr), sum(r["kept_nodes"] for r in rr)
        e0, e1 = sum(r["original_directed_edges"] for r in rr), sum(r["kept_directed_edges"] for r in rr)
        print(method, len(rr), f"{n0}/{n1}", f"{e0}/{e1}", f"{n1/n0:.4f}",
              f"{e1/e0:.4f}" if e0 else "NA", sum(r["components"] > 1 for r in rr))
    print("Saved:", out / "per_graph.csv")


if __name__ == "__main__":
    main()
