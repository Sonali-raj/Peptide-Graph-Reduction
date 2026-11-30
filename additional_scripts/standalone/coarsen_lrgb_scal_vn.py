#!/usr/bin/env python3
"""Coarsen LRGB Peptides-func molecular graphs with SCAL's default
Variation-Neighborhoods contraction algorithm.

The script is an adapter around the unmodified official SCAL repository.  It
processes every molecular graph independently and writes new graph dictionaries
without changing either the source LRGB files or the SCAL source code.

Faithful SCAL operations
------------------------
* unweighted, undirected adjacency is supplied to the official ``coarsen``;
* ``method='variation_neighborhoods'`` and ``K=10`` are used by default;
* the requested SCAL reduction is ``1 - retain_ratio``;
* coarse node features are ``X_c = C X``;
* coarse adjacency is the contracted adjacency with diagonal edges removed.

Molecular adapter operations (not defined by the original SCAL repository)
----------------------------------------------------------------------------
* each LRGB molecule is coarsened independently;
* disconnected components are handled independently, as in SCAL's loader;
* bond categories on each coarse edge are stored as their empirical
  composition plus log2(1 + multiplicity);
* graph labels, hashes, and available sample identifiers are preserved.

By default only Fold1 and Fold2 are coarsened because the SCAL protocol trains
and validates on coarse graphs but evaluates the learned model on original test
graphs.  Pass ``--folds Fold1 Fold2 Test`` only when a fully coarsened test set
is explicitly required.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import scipy as sp
from scipy import sparse
from scipy.sparse import csgraph
import torch
from tqdm import tqdm


FOLDS = ("Fold1", "Fold2", "Test")
FOLD_TO_RAW = {"Fold1": "train", "Fold2": "val", "Test": "test"}
EXPECTED_COUNTS = {"Fold1": 10873, "Fold2": 2331, "Test": 2331}
BOND_FEATURE_DIMS = (5, 6, 2)
METHOD = "variation_neighborhoods"
ADAPTER_VERSION = "scal-vn-lrgb-v1"
IDENTIFIER_KEYS = (
    "peptide_id",
    "global_index",
    "local_index",
    "sequence",
    "smiles",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data_split"),
        help="Directory containing graphs_Fold1, graphs_Fold2, and graphs_Test.",
    )
    parser.add_argument(
        "--scal-root",
        type=Path,
        default=Path(
            "~/my_conda_project/Application/Coarsening/repositories/SCAL-original"
        ).expanduser(),
        help="Root of the unchanged official SCAL repository.",
    )
    parser.add_argument(
        "--folds",
        nargs="+",
        choices=FOLDS,
        default=("Fold1", "Fold2"),
        help="Default implements coarse train/validation and original test.",
    )
    parser.add_argument(
        "--retain-ratio",
        type=float,
        default=0.5,
        help="Requested fraction of nodes retained; SCAL receives r=1-retain_ratio.",
    )
    parser.add_argument("--k", type=int, default=10, help="SCAL spectral subspace size.")
    parser.add_argument(
        "--min-component-nodes",
        type=int,
        default=11,
        help="Components smaller than this remain unchanged (official loader uses >10).",
    )
    parser.add_argument(
        "--tag",
        default=None,
        help="Output tag. Default: SCAL_VN_r<retain ratio>, e.g. SCAL_VN_r0p5.",
    )
    parser.add_argument(
        "--limit-per-fold",
        type=int,
        default=None,
        help="Process only the first N files per fold for a smoke test.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip existing outputs after checking their method, tag, and source hash.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace existing outputs. Cannot be combined with --resume.",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if not 0.0 < args.retain_ratio <= 1.0:
        parser.error("--retain-ratio must lie in (0, 1]")
    if args.k < 1:
        parser.error("--k must be at least 1")
    if args.min_component_nodes < 1:
        parser.error("--min-component-nodes must be at least 1")
    if args.limit_per_fold is not None and args.limit_per_fold < 1:
        parser.error("--limit-per-fold must be positive")
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite are mutually exclusive")
    if len(set(args.folds)) != len(args.folds):
        parser.error("--folds must not contain duplicates")

    args.data_dir = args.data_dir.expanduser().resolve()
    args.scal_root = args.scal_root.expanduser().resolve()
    if args.tag is None:
        ratio = f"{args.retain_ratio:g}".replace(".", "p")
        args.tag = f"SCAL_VN_r{ratio}"
    return args


def install_legacy_compatibility_aliases() -> None:
    """Supply aliases removed after the versions used by the SCAL repository."""
    if "bool" not in np.__dict__:
        np.bool = np.bool_  # type: ignore[attr-defined]
    if "int" not in np.__dict__:
        np.int = int  # type: ignore[attr-defined]
    if "Inf" not in np.__dict__:
        np.Inf = np.inf  # type: ignore[attr-defined]
    if "newaxis" not in sp.__dict__:
        sp.newaxis = np.newaxis  # type: ignore[attr-defined]


def load_scal_coarsener(scal_root: Path):
    gcn_root = scal_root / "GCN"
    module_path = gcn_root / "graph_coarsening" / "coarsening_utils.py"
    if not module_path.exists():
        raise FileNotFoundError(
            f"Could not find official SCAL coarsening code at {module_path}"
        )
    install_legacy_compatibility_aliases()
    sys.path.insert(0, str(gcn_root))
    try:
        from graph_coarsening.coarsening_utils import coarsen
    except Exception as exc:
        raise RuntimeError(
            "Could not import SCAL. In the environment used for this adapter, "
            "install pygsp==0.5.1, sortedcontainers, scipy, and matplotlib."
        ) from exc
    return coarsen


def scal_commit(scal_root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(scal_root), "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # PyTorch < 2.0
        return torch.load(path, map_location="cpu")


def numpy_value(value: Any, dtype=None) -> np.ndarray:
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def source_path(data_dir: Path, fold: str, local_index: int) -> Path:
    return data_dir / f"graphs_{fold}" / f"{fold}_{local_index:06d}.pt"


def output_path(data_dir: Path, tag: str, fold: str, local_index: int) -> Path:
    return data_dir / f"coarsened_{tag}_{fold}" / f"{fold}_{local_index:06d}.pt"


def load_raw_fold(data_dir: Path, fold: str, raw_cache: dict):
    if fold not in raw_cache:
        path = data_dir / "lrgb_raw" / "peptides-func" / "raw" / f"{FOLD_TO_RAW[fold]}.pt"
        if not path.exists():
            raise FileNotFoundError(
                f"Source graph lacks edge_attr and raw LRGB fallback is missing: {path}"
            )
        raw_cache[fold] = torch_load(path)
    return raw_cache[fold]


def ensure_edge_attr(
    graph: dict, data_dir: Path, fold: str, local_index: int, raw_cache: dict
) -> dict:
    if graph.get("edge_attr") is not None:
        return graph
    raw = load_raw_fold(data_dir, fold, raw_cache)[local_index]
    node_feats, edge_attr, edge_index, labels = raw
    saved_labels = numpy_value(graph["labels"], np.float32).reshape(-1)
    raw_labels = numpy_value(labels, np.float32).reshape(-1)
    if not np.array_equal(saved_labels, raw_labels):
        raise RuntimeError(f"Raw/saved label mismatch for {fold} index {local_index}")
    graph = dict(graph)
    graph["node_feats"] = numpy_value(node_feats, np.float32)
    graph["edge_attr"] = numpy_value(edge_attr, np.int64)
    graph["edge_index"] = numpy_value(edge_index, np.int64)
    return graph


def validate_fine_graph(graph: dict, path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
    if bonds.ndim != 2 or bonds.shape != (edges.shape[1], 3):
        raise RuntimeError(
            f"{path}: expected edge_attr [E,3], got {bonds.shape} for E={edges.shape[1]}"
        )
    if nodes.shape[0] < 1:
        raise RuntimeError(f"{path}: graph has no nodes")
    if edges.size and (edges.min() < 0 or edges.max() >= nodes.shape[0]):
        raise RuntimeError(f"{path}: edge endpoint is outside the node range")
    for column, cardinality in enumerate(BOND_FEATURE_DIMS):
        values = bonds[:, column]
        if values.size and (values.min() < 0 or values.max() >= cardinality):
            raise RuntimeError(
                f"{path}: bond feature {column} outside [0,{cardinality - 1}]"
            )
    return nodes, edges, bonds


def undirected_binary_adjacency(num_nodes: int, edge_index: np.ndarray):
    if edge_index.shape[1] == 0:
        return sparse.csr_matrix((num_nodes, num_nodes), dtype=np.float64)
    values = np.ones(edge_index.shape[1], dtype=np.float64)
    adjacency = sparse.coo_matrix(
        (values, (edge_index[0], edge_index[1])), shape=(num_nodes, num_nodes)
    ).tocsr()
    adjacency.data[:] = 1.0
    adjacency = adjacency.maximum(adjacency.T)
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    return adjacency


def assignments_from_c(C) -> np.ndarray:
    csc = C.tocsc()
    per_column = np.diff(csc.indptr)
    if not np.all(per_column == 1):
        raise RuntimeError("SCAL C must assign every fine node to exactly one coarse node")
    if np.any(csc.data <= 0):
        raise RuntimeError("SCAL C contains a non-positive membership")
    return csc.indices.astype(np.int64, copy=True)


def coarsen_components(
    adjacency,
    node_features: np.ndarray,
    retain_ratio: float,
    spectral_k: int,
    min_component_nodes: int,
    coarsen,
):
    import pygsp as gsp

    n_components, component_labels = csgraph.connected_components(
        adjacency, directed=False, return_labels=True
    )
    components = [np.flatnonzero(component_labels == index) for index in range(n_components)]
    components.sort(key=lambda values: (-values.size, int(values[0])))

    assignments = np.empty(adjacency.shape[0], dtype=np.int64)
    coarse_features = []
    expected_rows, expected_cols, expected_values = [], [], []
    offset = 0
    reduced_components = 0
    unchanged_components = 0
    reduction = 1.0 - retain_ratio

    for global_nodes in components:
        component_w = adjacency[global_nodes, :][:, global_nodes].tocsr()
        component_x = node_features[global_nodes]
        if global_nodes.size < min_component_nodes or retain_ratio == 1.0:
            C = sparse.eye(global_nodes.size, format="csc")
            Gc_w = component_w
            unchanged_components += 1
        else:
            graph = gsp.graphs.Graph(W=component_w)
            effective_k = min(spectral_k, max(1, graph.N - 1))
            C, Gc, _, _ = coarsen(
                graph,
                K=effective_k,
                r=reduction,
                method=METHOD,
                algorithm="greedy",
            )
            Gc_w = Gc.W.tocsr()
            if C.shape[0] < C.shape[1]:
                reduced_components += 1
            else:
                unchanged_components += 1

        local_assignment = assignments_from_c(C)
        assignments[global_nodes] = local_assignment + offset
        coarse_features.append(np.asarray(C.dot(component_x), dtype=np.float32))
        coo = Gc_w.tocoo()
        expected_rows.extend((coo.row + offset).tolist())
        expected_cols.extend((coo.col + offset).tolist())
        expected_values.extend(coo.data.astype(np.float64).tolist())
        offset += C.shape[0]

    features = np.concatenate(coarse_features, axis=0)
    expected = sparse.csr_matrix(
        (expected_values, (expected_rows, expected_cols)), shape=(offset, offset)
    )
    expected.setdiag(0)
    expected.eliminate_zeros()
    details = {
        "components": len(components),
        "reduced_components": reduced_components,
        "unchanged_components": unchanged_components,
    }
    return assignments, features, expected, details


def one_hot_bonds(bonds: np.ndarray) -> np.ndarray:
    encoded = [
        np.eye(cardinality, dtype=np.float32)[bonds[:, column]]
        for column, cardinality in enumerate(BOND_FEATURE_DIMS)
    ]
    return np.concatenate(encoded, axis=1)


def aggregate_coarse_edges(
    fine_edges: np.ndarray,
    fine_bonds: np.ndarray,
    assignments: np.ndarray,
    num_coarse_nodes: int,
):
    source = assignments[fine_edges[0]]
    target = assignments[fine_edges[1]]
    keep = source != target  # official SCAL removes diagonal coarse edges
    source, target = source[keep], target[keep]
    bonds = fine_bonds[keep]
    if source.size == 0:
        return (
            np.empty((2, 0), dtype=np.int64),
            np.empty((0,), dtype=np.float32),
            np.empty((0, sum(BOND_FEATURE_DIMS) + 1), dtype=np.float32),
        )

    keys = source * num_coarse_nodes + target
    unique_keys, inverse = np.unique(keys, return_inverse=True)
    coarse_source = unique_keys // num_coarse_nodes
    coarse_target = unique_keys % num_coarse_nodes
    counts = np.bincount(inverse, minlength=unique_keys.size).astype(np.float32)

    encoded = one_hot_bonds(bonds)
    sums = np.zeros((unique_keys.size, encoded.shape[1]), dtype=np.float32)
    np.add.at(sums, inverse, encoded)
    compositions = sums / counts[:, None]
    log_multiplicity = np.log1p(counts[:, None]) / math.log(2.0)
    features = np.concatenate((compositions, log_multiplicity), axis=1)
    edge_index = np.stack((coarse_source, coarse_target)).astype(np.int64)
    return edge_index, counts, features


def validate_adjacency(
    edge_index: np.ndarray,
    edge_weight: np.ndarray,
    expected,
    path: Path,
) -> None:
    actual = sparse.csr_matrix(
        (edge_weight.astype(np.float64), (edge_index[0], edge_index[1])),
        shape=expected.shape,
    )
    difference = actual - expected
    if difference.nnz and np.max(np.abs(difference.data)) > 1e-5:
        raise RuntimeError(
            f"{path}: assignment-derived molecular edges do not match SCAL Gc.W"
        )


def make_coarse_graph(
    fine: dict,
    source: Path,
    tag: str,
    retain_ratio: float,
    spectral_k: int,
    min_component_nodes: int,
    coarsen,
) -> tuple[dict, dict]:
    nodes, fine_edges, fine_bonds = validate_fine_graph(fine, source)
    adjacency = undirected_binary_adjacency(nodes.shape[0], fine_edges)
    assignments, coarse_nodes, expected_w, component_details = coarsen_components(
        adjacency,
        nodes,
        retain_ratio,
        spectral_k,
        min_component_nodes,
        coarsen,
    )
    k = coarse_nodes.shape[0]
    coarse_edges, edge_weight, edge_features = aggregate_coarse_edges(
        fine_edges, fine_bonds, assignments, k
    )
    validate_adjacency(coarse_edges, edge_weight, expected_w, source)
    node_mass = np.bincount(assignments, minlength=k).astype(np.float32)
    if np.any(node_mass < 1):
        raise RuntimeError(f"{source}: empty coarse node detected")

    coarse = {
        "adapter_version": ADAPTER_VERSION,
        "method": "SCAL",
        "coarsening_method": METHOD,
        "tag": tag,
        "requested_retain_ratio": float(retain_ratio),
        "actual_retain_ratio": float(k / nodes.shape[0]),
        "k": int(k),
        "node_feats": coarse_nodes,
        "node_mass": node_mass[:, None],
        "edge_index": coarse_edges,
        "edge_weight": edge_weight,
        "edge_features": edge_features,
        "assignments": assignments,
        "labels": numpy_value(fine["labels"], np.float32),
        "hash": fine["hash"],
        "source_num_nodes": int(nodes.shape[0]),
        "source_num_edges": int(fine_edges.shape[1]),
        "component_details": component_details,
        "node_feature_rule": "X_c = C X (official SCAL rule)",
        "edge_rule": (
            "SCAL contraction with diagonal removal; molecular bond-category "
            "composition plus log2(1 + multiplicity)"
        ),
    }
    for key in IDENTIFIER_KEYS:
        if key in fine:
            coarse[key] = fine[key]
    stats = {
        "fine_nodes": int(nodes.shape[0]),
        "coarse_nodes": int(k),
        "fine_edges": int(fine_edges.shape[1]),
        "coarse_edges": int(coarse_edges.shape[1]),
        "actual_retain_ratio": float(k / nodes.shape[0]),
        **component_details,
    }
    return coarse, stats


def validate_existing(path: Path, source_hash: str, tag: str) -> dict:
    saved = torch_load(path)
    if not isinstance(saved, dict):
        raise RuntimeError(f"Existing output is not a dictionary: {path}")
    checks = {
        "method": saved.get("method") == "SCAL",
        "coarsening_method": saved.get("coarsening_method") == METHOD,
        "tag": saved.get("tag") == tag,
        "hash": saved.get("hash") == source_hash,
        "adapter_version": saved.get("adapter_version") == ADAPTER_VERSION,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"Cannot resume incompatible {path}; failed checks: {failed}")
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
    fine_edges = sum(item["fine_edges"] for item in items)
    coarse_edges = sum(item["coarse_edges"] for item in items)
    ratios = np.asarray([item["actual_retain_ratio"] for item in items], dtype=float)
    return {
        "graphs": len(items),
        "fine_nodes": fine_nodes,
        "coarse_nodes": coarse_nodes,
        "global_retain_ratio": coarse_nodes / max(fine_nodes, 1),
        "per_graph_retain_ratio_mean": float(ratios.mean()),
        "per_graph_retain_ratio_std": float(ratios.std()),
        "per_graph_retain_ratio_min": float(ratios.min()),
        "per_graph_retain_ratio_max": float(ratios.max()),
        "fine_edges": fine_edges,
        "coarse_edges": coarse_edges,
        "reduced_components": sum(item.get("reduced_components", 0) for item in items),
        "unchanged_components": sum(item.get("unchanged_components", 0) for item in items),
    }


def process_fold(args, fold: str, coarsen) -> dict:
    input_dir = args.data_dir / f"graphs_{fold}"
    if not input_dir.is_dir():
        raise FileNotFoundError(input_dir)
    paths = sorted(input_dir.glob(f"{fold}_*.pt"))
    if args.limit_per_fold is None and len(paths) != EXPECTED_COUNTS[fold]:
        raise RuntimeError(
            f"{fold}: expected {EXPECTED_COUNTS[fold]} source files, found {len(paths)}"
        )
    if args.limit_per_fold is not None:
        paths = paths[: args.limit_per_fold]
    output_dir = args.data_dir / f"coarsened_{args.tag}_{fold}"
    output_dir.mkdir(parents=True, exist_ok=True)
    if not args.resume and not args.overwrite and any(output_dir.glob("*.pt")):
        raise FileExistsError(
            f"{output_dir} already contains .pt files. Use --resume or --overwrite."
        )

    raw_cache: dict = {}
    graph_stats = []
    skipped = 0
    for source in tqdm(paths, desc=f"SCAL-VN {fold}"):
        local_index = int(source.stem.rsplit("_", 1)[1])
        destination = output_path(args.data_dir, args.tag, fold, local_index)
        fine = torch_load(source)
        if not isinstance(fine, dict):
            raise RuntimeError(f"Expected graph dictionary in {source}")
        fine = ensure_edge_attr(fine, args.data_dir, fold, local_index, raw_cache)
        expected_hash = f"{fold}_{local_index:06d}"
        if fine.get("hash") != expected_hash:
            raise RuntimeError(
                f"Hash mismatch in {source}: {fine.get('hash')!r} != {expected_hash!r}"
            )
        if destination.exists() and args.resume:
            graph_stats.append(validate_existing(destination, expected_hash, args.tag))
            skipped += 1
            continue
        coarse, stats = make_coarse_graph(
            fine,
            source,
            args.tag,
            args.retain_ratio,
            args.k,
            args.min_component_nodes,
            coarsen,
        )
        atomic_torch_save(coarse, destination)
        graph_stats.append(stats)

    result = aggregate_fold_stats(graph_stats)
    result.update(
        {
            "source_directory": str(input_dir),
            "output_directory": str(output_dir),
            "resumed_files": skipped,
        }
    )
    return result


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    coarsen = load_scal_coarsener(args.scal_root)
    started = time.time()
    fold_stats = {}
    for fold in args.folds:
        fold_stats[fold] = process_fold(args, fold, coarsen)
        print(f"{fold}: {json.dumps(fold_stats[fold], indent=2)}")

    manifest = {
        "adapter_version": ADAPTER_VERSION,
        "method": "SCAL",
        "coarsening_method": METHOD,
        "official_repository": (
            "https://github.com/szzhang17/"
            "Scaling-Up-Graph-Neural-Networks-Via-Graph-Coarsening"
        ),
        "scal_root": str(args.scal_root),
        "scal_commit": scal_commit(args.scal_root),
        "dataset": "LRGB Peptides-func",
        "tag": args.tag,
        "requested_retain_ratio": args.retain_ratio,
        "scal_reduction_r": 1.0 - args.retain_ratio,
        "spectral_k": args.k,
        "min_component_nodes": args.min_component_nodes,
        "folds_coarsened": list(args.folds),
        "evaluation_protocol": {
            "train": "coarsened" if "Fold1" in args.folds else "original",
            "validation": "coarsened" if "Fold2" in args.folds else "original",
            "test": "coarsened" if "Test" in args.folds else "original",
        },
        "node_feature_rule": "X_c = C X (official SCAL)",
        "edge_rule": (
            "Official SCAL contraction removes diagonal coarse edges. "
            "Bond-category composition and log2(1 + multiplicity) are the "
            "molecular adaptation."
        ),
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
