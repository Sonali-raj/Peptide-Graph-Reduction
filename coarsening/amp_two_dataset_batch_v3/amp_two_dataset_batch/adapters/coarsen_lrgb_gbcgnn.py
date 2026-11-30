#!/usr/bin/env python3
"""GB-CGNN granular-ball coarsening adapter for LRGB Peptides-func.

The paper operates on one large node-classification graph and determines the
number of granular balls adaptively.  LRGB instead contains many molecular
graphs, while the requested benchmark requires a fixed retained-node ratio.
This adapter therefore preserves the paper's two defining operations—METIS
coarse initialization and highest-degree/two-source-BFS binary splitting—but
adds an explicit target stopping rule for a reproducible per-molecule ratio.

``--target-policy exact`` reaches ceil(ratio * N) supernodes. If
no quality-improving split remains, it uses the least-bad valid BFS split and
records that forced split. ``--target-policy paper`` (the default) ignores the
ratio, starts with floor(sqrt(N)) METIS balls, and recursively accepts only
strictly quality-improving splits, matching the repository algorithm.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
import torch
from tqdm import tqdm


FOLDS = ("Fold1", "Fold2", "Test")
FOLD_TO_RAW = {"Fold1": "train", "Fold2": "val", "Test": "test"}
EXPECTED_COUNTS = {"Fold1": 10873, "Fold2": 2331, "Test": 2331}
BOND_FEATURE_DIMS = (5, 6, 2)
METHOD = "metis_bfs_granular_ball"
ADAPTER_VERSION = "gbcgnn-lrgb-target-v1"
IDENTIFIER_KEYS = ("peptide_id", "global_index", "local_index", "sequence", "smiles")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--folds", nargs="+", choices=FOLDS, default=("Fold1",))
    parser.add_argument("--retain-ratio", type=float, default=0.5)
    parser.add_argument(
        "--target-policy", choices=("paper", "exact"), default="paper"
    )
    parser.add_argument("--tag", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-per-fold", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if not 0.0 < args.retain_ratio <= 1.0:
        parser.error("--retain-ratio must lie in (0, 1]")
    if args.limit_per_fold is not None and args.limit_per_fold < 1:
        parser.error("--limit-per-fold must be positive")
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite are mutually exclusive")
    if len(set(args.folds)) != len(args.folds):
        parser.error("--folds must not contain duplicates")
    args.data_dir = args.data_dir.expanduser().resolve()
    if args.tag is None:
        ratio = f"{args.retain_ratio:g}".replace(".", "p")
        args.tag = f"GBCGNN_r{ratio}_s{args.seed}"
    return args


def torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def numpy_value(value: Any, dtype=None) -> np.ndarray:
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def source_path(data_dir: Path, fold: str, index: int) -> Path:
    return data_dir / f"graphs_{fold}" / f"{fold}_{index:06d}.pt"


def output_path(data_dir: Path, tag: str, fold: str, index: int) -> Path:
    return data_dir / f"coarsened_{tag}_{fold}" / f"{fold}_{index:06d}.pt"


def load_raw_fold(data_dir: Path, fold: str, cache: dict):
    if fold not in cache:
        path = data_dir / "lrgb_raw" / "peptides-func" / "raw" / f"{FOLD_TO_RAW[fold]}.pt"
        if not path.exists():
            raise FileNotFoundError(f"Missing raw edge attributes: {path}")
        cache[fold] = torch_load(path)
    return cache[fold]


def ensure_edge_attr(graph: dict, data_dir: Path, fold: str, index: int, cache: dict) -> dict:
    if graph.get("edge_attr") is not None:
        return graph
    node_feats, edge_attr, edge_index, labels = load_raw_fold(data_dir, fold, cache)[index]
    if not np.array_equal(
        numpy_value(graph["labels"], np.float32).reshape(-1),
        numpy_value(labels, np.float32).reshape(-1),
    ):
        raise RuntimeError(f"Raw/saved label mismatch for {fold} index {index}")
    copied = dict(graph)
    copied["node_feats"] = numpy_value(node_feats, np.float32)
    copied["edge_attr"] = numpy_value(edge_attr, np.int64)
    copied["edge_index"] = numpy_value(edge_index, np.int64)
    return copied


def validate_fine_graph(graph: dict, path: Path):
    required = {"node_feats", "edge_index", "edge_attr", "labels", "hash"}
    missing = sorted(required.difference(graph))
    if missing:
        raise RuntimeError(f"{path} is missing keys: {missing}")
    nodes = numpy_value(graph["node_feats"], np.float32)
    edges = numpy_value(graph["edge_index"], np.int64)
    bonds = numpy_value(graph["edge_attr"], np.int64)
    if nodes.ndim != 2 or nodes.shape[1] != 9:
        raise RuntimeError(f"{path}: expected node_feats [N,9], got {nodes.shape}")
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise RuntimeError(f"{path}: expected edge_index [2,E], got {edges.shape}")
    if bonds.shape != (edges.shape[1], 3):
        raise RuntimeError(f"{path}: expected edge_attr [E,3], got {bonds.shape}")
    if nodes.shape[0] < 1:
        raise RuntimeError(f"{path}: graph has no nodes")
    if edges.size and (edges.min() < 0 or edges.max() >= nodes.shape[0]):
        raise RuntimeError(f"{path}: invalid edge endpoint")
    return nodes, edges, bonds


def undirected_adjacency(num_nodes: int, edge_index: np.ndarray) -> sparse.csr_matrix:
    if edge_index.shape[1] == 0:
        return sparse.csr_matrix((num_nodes, num_nodes), dtype=np.uint8)
    values = np.ones(edge_index.shape[1], dtype=np.uint8)
    adjacency = sparse.coo_matrix(
        (values, (edge_index[0], edge_index[1])), shape=(num_nodes, num_nodes)
    ).tocsr()
    adjacency.data[:] = 1
    adjacency = adjacency.maximum(adjacency.T)
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    return adjacency


def metis_initial_balls(
    adjacency: sparse.csr_matrix, target: int | None, seed: int
) -> list[np.ndarray]:
    n = adjacency.shape[0]
    paper_k = max(1, int(math.sqrt(n)))
    initial_k = paper_k if target is None else min(target, paper_k)
    if initial_k == 1:
        return [np.arange(n, dtype=np.int64)]
    try:
        import pymetis
    except ImportError as exc:
        raise RuntimeError(
            "GB-CGNN requires pymetis. Install it with: python -m pip install pymetis"
        ) from exc
    neighbors = [
        adjacency.indices[adjacency.indptr[i] : adjacency.indptr[i + 1]].tolist()
        for i in range(n)
    ]
    # PyMETIS versions differ in whether seed/options are exposed. The graph and
    # node order remain fixed; use options when the installed release supports it.
    kwargs = {"nparts": initial_k, "adjacency": neighbors}
    try:
        options = pymetis.Options(seed=seed)
        _, membership = pymetis.part_graph(options=options, **kwargs)
    except (TypeError, AttributeError):
        _, membership = pymetis.part_graph(**kwargs)
    labels = np.asarray(membership, dtype=np.int64)
    balls = [np.flatnonzero(labels == label) for label in range(initial_k)]
    balls = [ball for ball in balls if ball.size]
    balls.sort(key=lambda ball: int(ball.min()))
    return balls


def ball_quality(adjacency: sparse.csr_matrix, ball: np.ndarray) -> float:
    if ball.size == 0:
        return -math.inf
    internal_edges = float(adjacency[ball, :][:, ball].nnz) / 2.0
    return internal_edges / float(ball.size)


def bfs_distances(local: sparse.csr_matrix, start: int) -> np.ndarray:
    distance = np.full(local.shape[0], np.iinfo(np.int32).max, dtype=np.int64)
    distance[start] = 0
    queue = deque([start])
    while queue:
        node = queue.popleft()
        for neighbor in local.indices[local.indptr[node] : local.indptr[node + 1]]:
            if distance[neighbor] == np.iinfo(np.int32).max:
                distance[neighbor] = distance[node] + 1
                queue.append(int(neighbor))
    return distance


def propose_split(adjacency: sparse.csr_matrix, ball: np.ndarray):
    if ball.size < 2:
        return None
    local = adjacency[ball, :][:, ball].tocsr()
    degrees = np.diff(local.indptr)
    order = np.lexsort((ball, -degrees))
    center_a, center_b = int(order[0]), int(order[1])
    distance_a = bfs_distances(local, center_a)
    distance_b = bfs_distances(local, center_b)
    choose_a = distance_a <= distance_b
    if choose_a.all() or (~choose_a).all():
        # A disconnected or fully tied ball can otherwise yield an empty child.
        deterministic = np.argsort(ball, kind="stable")
        choose_a = np.zeros(ball.size, dtype=bool)
        choose_a[deterministic[: math.ceil(ball.size / 2)]] = True
    child_a, child_b = ball[choose_a], ball[~choose_a]
    parent_q = ball_quality(adjacency, ball)
    child_q = 0.5 * (
        ball_quality(adjacency, child_a) + ball_quality(adjacency, child_b)
    )
    return child_a, child_b, float(child_q - parent_q)


def granular_ball_partition(
    adjacency: sparse.csr_matrix, retain_ratio: float, target_policy: str, seed: int
):
    n = adjacency.shape[0]
    target = None if target_policy == "paper" else min(
        n, max(1, int(math.ceil(retain_ratio * n)))
    )
    balls = metis_initial_balls(adjacency, target, seed)
    accepted_adaptive = 0
    forced_target = 0
    while target is None or len(balls) < target:
        candidates = []
        for position, ball in enumerate(balls):
            proposal = propose_split(adjacency, ball)
            if proposal is not None:
                candidates.append((proposal[2], int(ball.size), -int(ball.min()), position, proposal))
        if not candidates:
            break
        candidates.sort(reverse=True, key=lambda item: item[:3])
        gain, _, _, position, proposal = candidates[0]
        if gain <= 0.0 and target_policy == "paper":
            break
        if gain > 0.0:
            accepted_adaptive += 1
        else:
            forced_target += 1
        child_a, child_b, _ = proposal
        balls[position : position + 1] = [child_a, child_b]
    balls.sort(key=lambda ball: int(ball.min()))
    assignments = np.empty(n, dtype=np.int64)
    for index, ball in enumerate(balls):
        assignments[ball] = index
    details = {
        "target_nodes": target,
        "initial_balls": min(target, max(1, int(math.sqrt(n))))
        if target is not None else max(1, int(math.sqrt(n))),
        "final_balls": len(balls),
        "adaptive_splits": accepted_adaptive,
        "forced_target_splits": forced_target,
        "target_reached": None if target is None else len(balls) == target,
    }
    return assignments, details


def one_hot_bonds(bonds: np.ndarray) -> np.ndarray:
    parts = [
        np.eye(cardinality, dtype=np.float32)[bonds[:, column]]
        for column, cardinality in enumerate(BOND_FEATURE_DIMS)
    ]
    return np.concatenate(parts, axis=1)


def aggregate_edges(edges, bonds, assignments, coarse_nodes):
    source, target = assignments[edges[0]], assignments[edges[1]]
    keep = source != target
    source, target, bonds = source[keep], target[keep], bonds[keep]
    if source.size == 0:
        return (
            np.empty((2, 0), dtype=np.int64),
            np.empty((0,), dtype=np.float32),
            np.empty((0, sum(BOND_FEATURE_DIMS) + 1), dtype=np.float32),
        )
    keys = source * coarse_nodes + target
    unique, inverse = np.unique(keys, return_inverse=True)
    counts = np.bincount(inverse, minlength=unique.size).astype(np.float32)
    encoded = one_hot_bonds(bonds)
    sums = np.zeros((unique.size, encoded.shape[1]), dtype=np.float32)
    np.add.at(sums, inverse, encoded)
    composition = sums / counts[:, None]
    features = np.concatenate(
        (composition, np.log2(1.0 + counts[:, None])), axis=1
    )
    edge_index = np.stack((unique // coarse_nodes, unique % coarse_nodes)).astype(np.int64)
    return edge_index, counts, features


def make_coarse_graph(fine, source, args):
    nodes, edges, bonds = validate_fine_graph(fine, source)
    adjacency = undirected_adjacency(nodes.shape[0], edges)
    assignments, details = granular_ball_partition(
        adjacency, args.retain_ratio, args.target_policy, args.seed
    )
    k = int(assignments.max()) + 1
    node_mass = np.bincount(assignments, minlength=k).astype(np.float32)
    coarse_nodes = np.zeros((k, nodes.shape[1]), dtype=np.float32)
    np.add.at(coarse_nodes, assignments, nodes)
    coarse_nodes /= node_mass[:, None]
    coarse_edges, edge_weight, edge_features = aggregate_edges(
        edges, bonds, assignments, k
    )
    coarse = {
        "adapter_version": ADAPTER_VERSION,
        "method": "GB-CGNN",
        "coarsening_method": METHOD,
        "paper_algorithm": "METIS initialization + degree-center two-source BFS splitting",
        "lrgb_adaptation": (
            "paper adaptive stopping applied independently per molecular graph"
            if args.target_policy == "paper"
            else "fixed target-ratio stopping per molecular graph"
        ),
        "target_policy": args.target_policy,
        "tag": args.tag,
        "requested_retain_ratio": (
            None if args.target_policy == "paper" else float(args.retain_ratio)
        ),
        "actual_retain_ratio": float(k / nodes.shape[0]),
        "k": k,
        "node_feats": coarse_nodes,
        "node_mass": node_mass[:, None],
        "edge_index": coarse_edges,
        "edge_weight": edge_weight,
        "edge_features": edge_features,
        "assignments": assignments,
        "labels": numpy_value(fine["labels"], np.float32),
        "hash": fine["hash"],
        "source_num_nodes": int(nodes.shape[0]),
        "source_num_edges": int(edges.shape[1]),
        "component_details": details,
        "node_feature_rule": "cluster mean, matching official transform_features; trainer reconstructs categorical compositions",
        "edge_rule": "contracted inter-ball edges; bond composition + log2 multiplicity",
    }
    for key in IDENTIFIER_KEYS:
        if key in fine:
            coarse[key] = fine[key]
    stats = {
        "fine_nodes": int(nodes.shape[0]),
        "coarse_nodes": k,
        "fine_edges": int(edges.shape[1]),
        "coarse_edges": int(coarse_edges.shape[1]),
        "actual_retain_ratio": float(k / nodes.shape[0]),
        **details,
    }
    return coarse, stats


def validate_existing(path: Path, source_hash: str, args) -> dict:
    saved = torch_load(path)
    checks = {
        "method": saved.get("method") == "GB-CGNN",
        "coarsening_method": saved.get("coarsening_method") == METHOD,
        "adapter_version": saved.get("adapter_version") == ADAPTER_VERSION,
        "tag": saved.get("tag") == args.tag,
        "hash": saved.get("hash") == source_hash,
        "ratio": saved.get("requested_retain_ratio") == (
            None if args.target_policy == "paper" else args.retain_ratio
        ),
        "target_policy": saved.get("target_policy") == args.target_policy,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"Cannot resume incompatible {path}; failed: {failed}")
    return {
        "fine_nodes": int(saved["source_num_nodes"]),
        "coarse_nodes": int(saved["k"]),
        "fine_edges": int(saved["source_num_edges"]),
        "coarse_edges": int(numpy_value(saved["edge_index"]).shape[1]),
        "actual_retain_ratio": float(saved["actual_retain_ratio"]),
        **saved.get("component_details", {}),
    }


def atomic_torch_save(value: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def aggregate_fold_stats(items: list[dict]) -> dict:
    fine_nodes = sum(item["fine_nodes"] for item in items)
    coarse_nodes = sum(item["coarse_nodes"] for item in items)
    ratios = np.asarray([item["actual_retain_ratio"] for item in items])
    return {
        "graphs": len(items),
        "fine_nodes": fine_nodes,
        "coarse_nodes": coarse_nodes,
        "global_retain_ratio": coarse_nodes / max(fine_nodes, 1),
        "per_graph_retain_ratio_mean": float(ratios.mean()),
        "per_graph_retain_ratio_std": float(ratios.std()),
        "per_graph_retain_ratio_min": float(ratios.min()),
        "per_graph_retain_ratio_max": float(ratios.max()),
        "fine_edges": sum(item["fine_edges"] for item in items),
        "coarse_edges": sum(item["coarse_edges"] for item in items),
        "adaptive_splits": sum(item.get("adaptive_splits", 0) for item in items),
        "forced_target_splits": sum(item.get("forced_target_splits", 0) for item in items),
        "target_failures": sum(
            item.get("target_reached") is False for item in items
        ),
    }


def process_fold(args, fold: str) -> dict:
    input_dir = args.data_dir / f"graphs_{fold}"
    paths = sorted(input_dir.glob(f"{fold}_*.pt"))
    if args.limit_per_fold is None and len(paths) != EXPECTED_COUNTS[fold]:
        raise RuntimeError(f"{fold}: expected {EXPECTED_COUNTS[fold]} files, found {len(paths)}")
    if args.limit_per_fold is not None:
        paths = paths[: args.limit_per_fold]
    output_dir = args.data_dir / f"coarsened_{args.tag}_{fold}"
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume and not args.overwrite and any(output_dir.glob("*.pt")):
        raise FileExistsError(f"{output_dir} contains .pt files; use --resume or --overwrite")
    cache, stats, resumed = {}, [], 0
    for source in tqdm(paths, desc=f"GB-CGNN {fold}"):
        index = int(source.stem.rsplit("_", 1)[1])
        destination = output_path(args.data_dir, args.tag, fold, index)
        fine = ensure_edge_attr(torch_load(source), args.data_dir, fold, index, cache)
        expected_hash = f"{fold}_{index:06d}"
        if fine.get("hash") != expected_hash:
            raise RuntimeError(f"Hash mismatch in {source}")
        if destination.exists() and args.resume:
            stats.append(validate_existing(destination, expected_hash, args))
            resumed += 1
            continue
        coarse, item_stats = make_coarse_graph(fine, source, args)
        atomic_torch_save(coarse, destination)
        stats.append(item_stats)
    result = aggregate_fold_stats(stats)
    result.update({
        "source_directory": str(input_dir),
        "output_directory": str(output_dir),
        "resumed_files": resumed,
    })
    return result


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    started = time.time()
    fold_stats = {}
    for fold in args.folds:
        fold_stats[fold] = process_fold(args, fold)
        print(f"{fold}: {json.dumps(fold_stats[fold], indent=2)}")
    manifest = {
        "adapter_version": ADAPTER_VERSION,
        "method": "GB-CGNN",
        "coarsening_method": METHOD,
        "paper": "Efficient and Scalable Granular-ball Graph Coarsening Method for Large-scale Graph Node Classification",
        "official_repository": "https://anonymous.4open.science/r/1-141D/",
        "dataset": "LRGB Peptides-func",
        "tag": args.tag,
        "requested_retain_ratio": (
            None if args.target_policy == "paper" else args.retain_ratio
        ),
        "target_policy": args.target_policy,
        "fixed_ratio_is_lrgb_adapter": args.target_policy == "exact",
        "folds_coarsened": list(args.folds),
        "recommended_evaluation_protocol": {
            "train": "coarsened Fold1",
            "validation": "original Fold2",
            "test": "original Test",
        },
        "seed": args.seed,
        "limited_smoke_test": args.limit_per_fold,
        "elapsed_minutes": (time.time() - started) / 60.0,
        "fold_statistics": fold_stats,
    }
    manifest_path = args.data_dir / f"coarsened_{args.tag}_manifest.json"
    temporary = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary.replace(manifest_path)
    print(f"Saved manifest: {manifest_path}")


if __name__ == "__main__":
    main()
