#!/usr/bin/env python3
"""Coarsen LRGB Peptides-func graphs with the official GW-KGC method.

The ICML 2023 paper calls the proposed method Kernel Graph Coarsening (KGC),
while the official repository uses the command/method name ``wgc``.  This
adapter imports the repository's unchanged ``weighted_graph_coarsening`` and
applies it independently to every peptide graph.

Faithful official operations
----------------------------
* normalized signless-Laplacian kernel ``I + D^-1/2 A D^-1/2``;
* weighted kernel K-means, with uniform node mass by default;
* K-means++ initialization and 10 initializations by default;
* target node count ``ceil(retain_ratio * N)``, with a minimum of five;
* GW-GCN propagation matrix ``Cbar D^-1/2 A D^-1/2 Cp^T``.

Molecular adapter operations
----------------------------
* nine categorical atom fields are one-hot encoded separately and averaged
  inside every supernode (173 dimensions total);
* categorical bond fields are represented by their composition on each
  coarse edge plus ``log2(1 + multiplicity)``;
* labels, hashes, and available identifiers are preserved.

By default only Fold1 and Fold2 are coarsened.  Test remains original for the
coarse-train/original-test transfer experiment.
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import subprocess
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm


COMMON_FILE = Path(__file__).with_name("coarsen_lrgb_scal_vn.py")
if not COMMON_FILE.exists():
    raise FileNotFoundError(
        f"Required companion file is missing: {COMMON_FILE}\n"
        "Place both coarsening scripts in the same directory."
    )
spec = importlib.util.spec_from_file_location("lrgb_coarsening_common", COMMON_FILE)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not load common LRGB coarsening helpers: {COMMON_FILE}")
common = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = common
spec.loader.exec_module(common)


FOLDS = common.FOLDS
EXPECTED_COUNTS = common.EXPECTED_COUNTS
BOND_FEATURE_DIMS = common.BOND_FEATURE_DIMS
ATOM_FEATURE_DIMS = (119, 4, 12, 12, 10, 6, 6, 2, 2)
NODE_FEATURE_DIM = sum(ATOM_FEATURE_DIMS)
METHOD = "KGC"
REPOSITORY_METHOD = "wgc"
ADAPTER_VERSION = "gw-kgc-lrgb-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data_split"))
    parser.add_argument(
        "--gw-root",
        type=Path,
        default=Path(
            "~/my_conda_project/Application/Coarsening/repositories/GW-Graph-Coarsening"
        ).expanduser(),
        help="Root of the unchanged official GW-Graph-Coarsening repository.",
    )
    parser.add_argument("--folds", nargs="+", choices=FOLDS, default=("Fold1", "Fold2"))
    parser.add_argument(
        "--retain-ratio", type=float, default=0.5,
        help="Requested fraction of nodes retained. Use 0.3 to match the paper's GCN experiment.",
    )
    parser.add_argument(
        "--min-coarse-nodes", type=int, default=5,
        help="Minimum target size, matching getReducedN(..., k=5, ratio) in the repository.",
    )
    parser.add_argument("--n-init", type=int, default=10)
    parser.add_argument(
        "--node-weighting", choices=("uniform", "degree"), default="uniform",
        help="The official vanilla molecular experiment uses uniform node mass.",
    )
    parser.add_argument(
        "--normalized-signless", action=argparse.BooleanOptionalAction, default=True,
        help="Use I + D^-1/2 A D^-1/2; disable for D + A.",
    )
    parser.add_argument("--tag", default=None)
    parser.add_argument("--limit-per-fold", type=int, default=None)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if not 0.0 < args.retain_ratio <= 1.0:
        parser.error("--retain-ratio must lie in (0, 1]")
    if args.min_coarse_nodes < 1:
        parser.error("--min-coarse-nodes must be positive")
    if args.n_init < 1:
        parser.error("--n-init must be positive")
    if args.limit_per_fold is not None and args.limit_per_fold < 1:
        parser.error("--limit-per-fold must be positive")
    if args.resume and args.overwrite:
        parser.error("--resume and --overwrite are mutually exclusive")
    if len(set(args.folds)) != len(args.folds):
        parser.error("--folds must not contain duplicates")
    args.data_dir = args.data_dir.expanduser().resolve()
    args.gw_root = args.gw_root.expanduser().resolve()
    if args.tag is None:
        ratio = f"{args.retain_ratio:g}".replace(".", "p")
        args.tag = f"GW_KGC_r{ratio}_s{args.seed}"
    return args


def install_optional_sgwl_stubs() -> None:
    """The repository imports optional S-GWL modules even when KGC is used."""
    if "s-gwl.methods.DataIO" in sys.modules:
        return
    package = types.ModuleType("s-gwl")
    package.__path__ = []
    methods = types.ModuleType("s-gwl.methods")
    methods.__path__ = []
    data_io = types.ModuleType("s-gwl.methods.DataIO")
    toolkit = types.ModuleType("s-gwl.methods.GromovWassersteinGraphToolkit")
    sys.modules.update({
        "s-gwl": package,
        "s-gwl.methods": methods,
        "s-gwl.methods.DataIO": data_io,
        "s-gwl.methods.GromovWassersteinGraphToolkit": toolkit,
    })


def load_official_kgc(gw_root: Path):
    module_path = gw_root / "coarsening.py"
    backend_path = gw_root / "pygkernels" / "cluster" / "kkmeans.py"
    if not module_path.exists() or not backend_path.exists():
        raise FileNotFoundError(
            f"Could not find the official GW-KGC implementation under {gw_root}"
        )
    common.install_legacy_compatibility_aliases()
    install_optional_sgwl_stubs()
    sys.path.insert(0, str(gw_root))
    try:
        module = importlib.import_module("coarsening")
    except Exception as exc:
        raise RuntimeError(
            "Could not import the official GW repository. Run this adapter in the "
            "modern LRGB environment and install scikit-learn, networkx, pygsp, "
            "sortedcontainers, scipy, and matplotlib."
        ) from exc
    loaded_from = Path(module.__file__).resolve()
    if loaded_from != module_path.resolve():
        raise RuntimeError(f"Imported the wrong coarsening.py: {loaded_from}")
    return module.weighted_graph_coarsening


def repository_commit(gw_root: Path) -> str | None:
    try:
        return subprocess.check_output(
            ["git", "-C", str(gw_root), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def binary_adjacency(num_nodes: int, edges: np.ndarray) -> np.ndarray:
    adjacency = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    if edges.shape[1]:
        adjacency[edges[0], edges[1]] = 1.0
        adjacency = np.maximum(adjacency, adjacency.T)
    np.fill_diagonal(adjacency, 0.0)
    return adjacency


def normalized_adjacency(adjacency: np.ndarray) -> np.ndarray:
    degree = adjacency.sum(axis=1)
    inv_sqrt = np.zeros_like(degree)
    positive = degree > 0
    inv_sqrt[positive] = 1.0 / np.sqrt(degree[positive])
    return inv_sqrt[:, None] * adjacency * inv_sqrt[None, :]


def signless_kernel(adjacency: np.ndarray, normalized: bool) -> np.ndarray:
    if normalized:
        return np.eye(adjacency.shape[0], dtype=np.float64) + normalized_adjacency(adjacency)
    degree = adjacency.sum(axis=1)
    return np.diag(degree) + adjacency


def one_hot_atoms(nodes: np.ndarray) -> np.ndarray:
    if nodes.ndim != 2 or nodes.shape[1] != len(ATOM_FEATURE_DIMS):
        raise RuntimeError(f"Expected categorical atom features [N,9], got {nodes.shape}")
    encoded = []
    for column, cardinality in enumerate(ATOM_FEATURE_DIMS):
        values = nodes[:, column].astype(np.int64, copy=False)
        if values.size and (values.min() < 0 or values.max() >= cardinality):
            raise RuntimeError(
                f"Atom feature {column} outside [0,{cardinality - 1}]"
            )
        encoded.append(np.eye(cardinality, dtype=np.float32)[values])
    return np.concatenate(encoded, axis=1)


def validate_membership(Q: np.ndarray, num_nodes: int, target: int) -> np.ndarray:
    Q = np.asarray(Q)
    if Q.shape != (num_nodes, target):
        raise RuntimeError(f"Expected membership Q [{num_nodes},{target}], got {Q.shape}")
    if not np.all((Q == 0) | (Q == 1)) or not np.all(Q.sum(axis=1) == 1):
        raise RuntimeError("Official KGC returned a non-binary or non-exclusive membership")
    mass = Q.sum(axis=0)
    if np.any(mass == 0):
        raise RuntimeError("Official KGC returned an empty supernode")
    return np.argmax(Q, axis=1).astype(np.int64)


def aggregate_edges(
    fine_edges: np.ndarray,
    fine_bonds: np.ndarray,
    assignments: np.ndarray,
    propagation: np.ndarray,
):
    k = propagation.shape[0]
    src_group = assignments[fine_edges[0]]
    dst_group = assignments[fine_edges[1]]
    keys = src_group * k + dst_group
    bond_one_hot = common.one_hot_bonds(fine_bonds)
    unique_keys, inverse = np.unique(keys, return_inverse=True)
    counts = np.bincount(inverse, minlength=unique_keys.size).astype(np.float32)
    sums = np.zeros((unique_keys.size, bond_one_hot.shape[1]), dtype=np.float32)
    np.add.at(sums, inverse, bond_one_hot)
    row_for_key = {int(key): row for row, key in enumerate(unique_keys.tolist())}

    rows, cols = np.nonzero(np.abs(propagation) > 1e-12)
    order = np.lexsort((cols, rows))
    rows, cols = rows[order], cols[order]
    coarse_keys = rows * k + cols
    source_rows = np.fromiter(
        (row_for_key.get(int(key), -1) for key in coarse_keys),
        dtype=np.int64, count=coarse_keys.size,
    )
    if np.any(source_rows < 0):
        raise RuntimeError(
            "GW-GCN propagation contains an edge with no molecular bond support"
        )
    selected_counts = counts[source_rows]
    composition = sums[source_rows] / selected_counts[:, None]
    multiplicity = np.log1p(selected_counts[:, None]) / math.log(2.0)
    edge_features = np.concatenate((composition, multiplicity), axis=1)
    edge_index = np.stack((rows, cols)).astype(np.int64)
    edge_weight = propagation[rows, cols].astype(np.float32)
    return edge_index, edge_weight, edge_features, selected_counts


def make_coarse_graph(fine: dict, source: Path, args, official_kgc):
    nodes, fine_edges, fine_bonds = common.validate_fine_graph(fine, source)
    adjacency = binary_adjacency(nodes.shape[0], fine_edges)
    target = min(
        nodes.shape[0],
        max(args.min_coarse_nodes, int(math.ceil(args.retain_ratio * nodes.shape[0]))),
    )
    kernel = signless_kernel(adjacency, args.normalized_signless)
    sample_weight = adjacency.sum(axis=1) if args.node_weighting == "degree" else None
    if sample_weight is not None and np.any(sample_weight <= 0):
        raise RuntimeError(f"{source}: degree weighting is invalid with isolated nodes")
    _, Q, official_idx = official_kgc(
        kernel,
        target,
        scale=2,
        seed=args.seed,
        n_init=args.n_init,
        sample_weight=sample_weight,
        init="k-means++",
        tol_empty=False,
    )
    Q = np.asarray(Q, dtype=np.float64)
    assignments = validate_membership(Q, nodes.shape[0], target)
    if official_idx is None or not np.array_equal(
        assignments, np.asarray(official_idx, dtype=np.int64).reshape(-1)
    ):
        raise RuntimeError("Official KGC labels and membership matrix disagree")

    mass = Q.sum(axis=0).astype(np.float32)
    averaging = Q / mass[None, :]
    atom_features = one_hot_atoms(nodes.astype(np.int64, copy=False))
    coarse_nodes = (averaging.T @ atom_features).astype(np.float32)

    # Exact GCN matrix used by the official molecular experiment:
    # Cbar (D^-1/2 A D^-1/2) Cp^T, represented here with Q=Cp^T.
    propagation = averaging.T @ normalized_adjacency(adjacency) @ Q
    edge_index, edge_weight, edge_features, bond_multiplicity = aggregate_edges(
        fine_edges, fine_bonds, assignments, propagation
    )

    coarse = {
        "adapter_version": ADAPTER_VERSION,
        "method": "GW-KGC",
        "repository_method": REPOSITORY_METHOD,
        "coarsening_method": "weighted_kernel_kmeans",
        "tag": args.tag,
        "requested_retain_ratio": float(args.retain_ratio),
        "actual_retain_ratio": float(target / nodes.shape[0]),
        "k": int(target),
        "node_feats": coarse_nodes,
        "node_mass": mass[:, None],
        "edge_index": edge_index,
        "edge_weight": edge_weight,
        "edge_features": edge_features,
        "bond_multiplicity": bond_multiplicity,
        "assignments": assignments,
        "membership_matrix": Q.T.astype(np.uint8),
        "labels": common.numpy_value(fine["labels"], np.float32),
        "hash": fine["hash"],
        "source_num_nodes": int(nodes.shape[0]),
        "source_num_edges": int(fine_edges.shape[1]),
        "kernel": (
            "I + D^-1/2 A D^-1/2" if args.normalized_signless else "D + A"
        ),
        "node_weighting": args.node_weighting,
        "n_init": int(args.n_init),
        "node_feature_rule": "per-field one-hot followed by Cbar X (cluster mean)",
        "edge_rule": (
            "official asymmetric GW-GCN propagation; molecular bond-category "
            "composition plus log2(1 + multiplicity)"
        ),
    }
    for key in common.IDENTIFIER_KEYS:
        if key in fine:
            coarse[key] = fine[key]
    stats = {
        "fine_nodes": int(nodes.shape[0]),
        "coarse_nodes": int(target),
        "fine_edges": int(fine_edges.shape[1]),
        "coarse_edges": int(edge_index.shape[1]),
        "actual_retain_ratio": float(target / nodes.shape[0]),
    }
    return coarse, stats


def validate_existing(path: Path, source_hash: str, args) -> dict:
    saved = common.torch_load(path)
    checks = {
        "method": saved.get("method") == "GW-KGC",
        "repository_method": saved.get("repository_method") == REPOSITORY_METHOD,
        "tag": saved.get("tag") == args.tag,
        "hash": saved.get("hash") == source_hash,
        "adapter_version": saved.get("adapter_version") == ADAPTER_VERSION,
        "ratio": saved.get("requested_retain_ratio") == args.retain_ratio,
        "n_init": saved.get("n_init") == args.n_init,
        "node_weighting": saved.get("node_weighting") == args.node_weighting,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"Cannot resume incompatible {path}; failed: {failed}")
    return {
        "fine_nodes": int(saved["source_num_nodes"]),
        "coarse_nodes": int(saved["k"]),
        "fine_edges": int(saved["source_num_edges"]),
        "coarse_edges": int(common.numpy_value(saved["edge_index"]).shape[1]),
        "actual_retain_ratio": float(saved["actual_retain_ratio"]),
    }


def aggregate_stats(items: list[dict]) -> dict:
    fine_nodes = sum(item["fine_nodes"] for item in items)
    coarse_nodes = sum(item["coarse_nodes"] for item in items)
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
        "fine_edges": sum(item["fine_edges"] for item in items),
        "coarse_edges": sum(item["coarse_edges"] for item in items),
    }


def process_fold(args, fold: str, official_kgc) -> dict:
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
    raw_cache, graph_stats, skipped = {}, [], 0
    for source in tqdm(paths, desc=f"GW-KGC {fold}"):
        local_index = int(source.stem.rsplit("_", 1)[1])
        destination = common.output_path(args.data_dir, args.tag, fold, local_index)
        fine = common.torch_load(source)
        if not isinstance(fine, dict):
            raise RuntimeError(f"Expected graph dictionary in {source}")
        fine = common.ensure_edge_attr(fine, args.data_dir, fold, local_index, raw_cache)
        expected_hash = f"{fold}_{local_index:06d}"
        if fine.get("hash") != expected_hash:
            raise RuntimeError(
                f"Hash mismatch in {source}: {fine.get('hash')!r} != {expected_hash!r}"
            )
        if destination.exists() and args.resume:
            graph_stats.append(validate_existing(destination, expected_hash, args))
            skipped += 1
            continue
        coarse, stats = make_coarse_graph(fine, source, args, official_kgc)
        common.atomic_torch_save(coarse, destination)
        graph_stats.append(stats)
    result = aggregate_stats(graph_stats)
    result.update({
        "source_directory": str(input_dir),
        "output_directory": str(output_dir),
        "resumed_files": skipped,
    })
    return result


def main() -> None:
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    official_kgc = load_official_kgc(args.gw_root)
    started = time.time()
    fold_stats = {}
    for fold in args.folds:
        fold_stats[fold] = process_fold(args, fold, official_kgc)
        print(f"{fold}: {json.dumps(fold_stats[fold], indent=2)}")
    manifest = {
        "adapter_version": ADAPTER_VERSION,
        "method": "GW-KGC",
        "repository_method": REPOSITORY_METHOD,
        "coarsening_method": "weighted_kernel_kmeans",
        "official_repository": "https://github.com/ychen-stat-ml/GW-Graph-Coarsening",
        "paper": "A Gromov--Wasserstein Geometric View of Spectrum-Preserving Graph Coarsening",
        "gw_root": str(args.gw_root),
        "gw_commit": repository_commit(args.gw_root),
        "dataset": "LRGB Peptides-func",
        "tag": args.tag,
        "requested_retain_ratio": args.retain_ratio,
        "min_coarse_nodes": args.min_coarse_nodes,
        "kernel": (
            "I + D^-1/2 A D^-1/2" if args.normalized_signless else "D + A"
        ),
        "node_weighting": args.node_weighting,
        "initialization": "k-means++",
        "n_init": args.n_init,
        "seed": args.seed,
        "folds_coarsened": list(args.folds),
        "evaluation_protocol": {
            "train": "coarsened" if "Fold1" in args.folds else "original",
            "validation": "coarsened" if "Fold2" in args.folds else "original",
            "test": "coarsened" if "Test" in args.folds else "original",
        },
        "node_feature_rule": "per-field one-hot followed by Cbar X (cluster mean)",
        "edge_rule": (
            "Official asymmetric GW-GCN propagation. Bond composition is an "
            "LRGB molecular adapter extension used by GINE."
        ),
        "limited_smoke_test": args.limit_per_fold,
        "elapsed_minutes": (time.time() - started) / 60.0,
        "fold_statistics": fold_stats,
    }
    path = args.data_dir / f"coarsened_{args.tag}_manifest.json"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary.replace(path)
    print(f"Saved manifest: {path}")


if __name__ == "__main__":
    main()
