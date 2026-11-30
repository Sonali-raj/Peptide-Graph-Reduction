#!/usr/bin/env python3
"""Coarsen LRGB molecular graphs with the official NOPE merge routine.

This file is intentionally isolated from the upstream NOPE entry points.  It
loads one graph dictionary per .pt file, calls model.merge.hierarchical_merge,
converts the returned merge tree into a fine-to-coarse assignment, and saves a
dictionary compatible with the existing LRGB loaders.  PyG ``Data`` inputs are
also accepted for portability to future datasets.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch_geometric.data import Data


SCRIPT_DIR = Path(__file__).resolve().parent
NOPE_ROOT = SCRIPT_DIR.parent
if str(NOPE_ROOT) not in sys.path:
    sys.path.insert(0, str(NOPE_ROOT))

from model.merge import hierarchical_merge  # noqa: E402

try:
    from ogb.utils.features import get_atom_feature_dims, get_bond_feature_dims
except ImportError as exc:  # pragma: no cover
    raise SystemExit("Install OGB first: pip install ogb") from exc


ATOM_DIMS = tuple(int(v) for v in get_atom_feature_dims())
BOND_DIMS = tuple(int(v) for v in get_bond_feature_dims())


class QuietLogger:
    def info(self, *_args, **_kwargs):
        return None


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Apply official NOPE to per-molecule LRGB PyG graphs."
    )
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--folds", nargs="+", default=["Fold1", "Fold2", "Test"])
    p.add_argument("--retain-ratio", type=float, default=0.5)
    p.add_argument("--tag", default="NOPE_r0p5_s42")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--limit", type=int, default=None,
                   help="Process at most this many graphs per split (smoke tests).")
    p.add_argument("--verbose-nope", action="store_true")
    return p.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not (0.0 < args.retain_ratio <= 1.0):
        raise ValueError("--retain-ratio must be in (0, 1].")
    if not args.data_dir.is_dir():
        raise FileNotFoundError(f"Data directory not found: {args.data_dir}")
    if not args.tag or "/" in args.tag:
        raise ValueError("--tag must be a non-empty directory-safe name.")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _as_cpu_tensor(value, dtype=None) -> torch.Tensor:
    result = value.detach().cpu() if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    return result.to(dtype=dtype) if dtype is not None else result


def load_graph(path: Path) -> Data:
    try:
        obj = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # older PyTorch
        obj = torch.load(path, map_location="cpu")
    if isinstance(obj, Data):
        obj.source_storage_format = "pyg_data"
        return obj
    if isinstance(obj, dict):
        # The project's LRGB files use NumPy dictionaries rather than PyG's
        # conventional x/y names:
        #   edge_index, node_feats, labels, hash, seq_len
        if "node_feats" in obj and "edge_index" in obj:
            x = _as_cpu_tensor(obj["node_feats"])
            edge_index = _as_cpu_tensor(obj["edge_index"], torch.long)
            if x.ndim != 2:
                raise ValueError(f"node_feats in {path} must be rank 2, got {tuple(x.shape)}")
            data = Data(x=x, edge_index=edge_index, num_nodes=int(x.size(0)))
            data.source_storage_format = "lrgb_numpy_dict"
            if "labels" in obj:
                data.labels = _as_cpu_tensor(obj["labels"])
                data.y = data.labels.clone()
            if "edge_feats" in obj:
                data.edge_attr = _as_cpu_tensor(obj["edge_feats"])
            elif "edge_attr" in obj:
                data.edge_attr = _as_cpu_tensor(obj["edge_attr"])
            # Preserve all remaining metadata and NOPE membership arrays. This
            # also makes saved dictionaries reloadable for --resume.
            reserved = {"node_feats", "edge_index", "labels", "edge_feats", "edge_attr"}
            for key, value in obj.items():
                if key in reserved:
                    continue
                data[key] = _as_cpu_tensor(value) if isinstance(value, (np.ndarray, torch.Tensor)) else value
            return data
        # Standard PyG-compatible dictionaries remain supported.
        data = Data.from_dict(obj)
        data.source_storage_format = "pyg_dict"
        return data
    raise TypeError(f"Unsupported object in {path}: {type(obj)!r}")


def graph_for_save(data: Data):
    """Return the storage representation expected by the source pipeline."""
    storage = getattr(data, "source_storage_format", "pyg_data")
    if storage != "lrgb_numpy_dict":
        return data

    result = {
        "edge_index": data.edge_index.detach().cpu().numpy().astype(np.int64, copy=False),
        "node_feats": data.x.detach().cpu().numpy(),
        "labels": data.labels.detach().cpu().numpy(),
        "hash": data.hash,
        "seq_len": int(data.seq_len),
        # Extra fields are ignored by the existing training loader, but allow
        # exact coarsening verification and lossless cluster inspection.
        "coarsening_method": "NOPE",
        "requested_retain_ratio": float(data.requested_retain_ratio),
        "original_num_nodes": int(data.original_num_nodes),
        "original_num_edges": int(data.original_num_edges),
        "cluster": data.cluster.detach().cpu().numpy().astype(np.int64, copy=False),
        "member_ptr": data.member_ptr.detach().cpu().numpy().astype(np.int64, copy=False),
        "member_index": data.member_index.detach().cpu().numpy().astype(np.int64, copy=False),
        "coarse_node_size": data.coarse_node_size.detach().cpu().numpy().astype(np.int64, copy=False),
        "atom_composition": data.atom_composition.detach().cpu().numpy(),
        "edge_weight": data.edge_weight.detach().cpu().numpy(),
    }
    edge_attr = getattr(data, "edge_attr", None)
    if edge_attr is not None:
        result["edge_feats"] = edge_attr.detach().cpu().numpy()
    bond_composition = getattr(data, "bond_composition", None)
    if bond_composition is not None:
        result["bond_composition"] = bond_composition.detach().cpu().numpy()
    return result


def validate_categorical(x: torch.Tensor, dims: Sequence[int], name: str) -> torch.Tensor:
    if x is None or x.ndim != 2 or x.size(1) != len(dims):
        shape = None if x is None else tuple(x.shape)
        raise ValueError(f"{name} must have shape [N,{len(dims)}], got {shape}")
    x = x.long().cpu()
    for column, width in enumerate(dims):
        if x.numel() and (int(x[:, column].min()) < 0 or int(x[:, column].max()) >= width):
            raise ValueError(
                f"{name} column {column} is outside [0,{width - 1}]"
            )
    return x


def categorical_one_hot(x: torch.Tensor, dims: Sequence[int]) -> torch.Tensor:
    parts = [F.one_hot(x[:, j], num_classes=width).float()
             for j, width in enumerate(dims)]
    result = torch.cat(parts, dim=1)
    # Every atom has the same number of categorical fields; normalization keeps
    # NOPE's dot-product scale independent of that field count.
    return F.normalize(result, p=2, dim=1)


def expand_merge_node(node_id: int, n_fine: int,
                      merge_tree: Dict[int, Tuple[int, int]],
                      cache: Dict[int, List[int]]) -> List[int]:
    if node_id < n_fine:
        return [node_id]
    if node_id in cache:
        return cache[node_id]
    left, right = merge_tree[node_id]
    leaves = (
        expand_merge_node(int(left), n_fine, merge_tree, cache)
        + expand_merge_node(int(right), n_fine, merge_tree, cache)
    )
    cache[node_id] = leaves
    return leaves


def assignment_from_info(info: dict, n_fine: int) -> Tuple[torch.Tensor, List[List[int]]]:
    merge_tree = {int(k): (int(v[0]), int(v[1]))
                  for k, v in info["merge_tree"].items()}
    final_ids = sorted(int(v) for v in info["final_node_ids"])
    clusters: List[List[int]] = []
    cache: Dict[int, List[int]] = {}
    for final_id in final_ids:
        members = sorted(expand_merge_node(final_id, n_fine, merge_tree, cache))
        clusters.append(members)

    cluster = torch.full((n_fine,), -1, dtype=torch.long)
    for coarse_id, members in enumerate(clusters):
        cluster[torch.tensor(members, dtype=torch.long)] = coarse_id
    if bool((cluster < 0).any()) or len(torch.unique(cluster)) != len(clusters):
        raise RuntimeError("NOPE merge tree did not produce a valid node partition.")
    return cluster, clusters


def aggregate_nodes(x: torch.Tensor, clusters: List[List[int]]) -> Tuple[torch.Tensor, torch.Tensor]:
    modes, compositions = [], []
    offsets = np.cumsum((0,) + ATOM_DIMS)
    for members in clusters:
        rows = x[torch.tensor(members, dtype=torch.long)]
        mode_row = torch.stack([torch.mode(rows[:, j]).values
                                for j in range(rows.size(1))])
        one_hot = categorical_one_hot(rows, ATOM_DIMS)
        # Store an unnormalized probability composition for the shared
        # categorical atom encoder used by aligned downstream models.
        comp_parts = []
        for j, width in enumerate(ATOM_DIMS):
            start, end = int(offsets[j]), int(offsets[j + 1])
            comp_parts.append(one_hot[:, start:end].mean(0) * math.sqrt(len(ATOM_DIMS)))
        modes.append(mode_row)
        compositions.append(torch.cat(comp_parts))
    return torch.stack(modes).long(), torch.stack(compositions).float()


def aggregate_edges(edge_index: torch.Tensor, edge_attr: torch.Tensor | None,
                    cluster: torch.Tensor):
    edge_index = edge_index.long().cpu()
    if edge_attr is not None:
        edge_attr = validate_categorical(edge_attr, BOND_DIMS, "edge_attr")
    grouped: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for eid in range(edge_index.size(1)):
        cu = int(cluster[int(edge_index[0, eid])])
        cv = int(cluster[int(edge_index[1, eid])])
        if cu != cv:
            grouped[(cu, cv)].append(eid)

    if not grouped:
        return (
            torch.empty((2, 0), dtype=torch.long),
            (torch.empty((0, len(BOND_DIMS)), dtype=torch.long)
             if edge_attr is not None else None),
            (torch.empty((0, sum(BOND_DIMS)), dtype=torch.float32)
             if edge_attr is not None else None),
            torch.empty((0,), dtype=torch.float32),
        )

    keys = sorted(grouped)
    coarse_edge_index = torch.tensor(keys, dtype=torch.long).t().contiguous()
    modes, compositions, weights = [], [], []
    for key in keys:
        if edge_attr is not None:
            rows = edge_attr[torch.tensor(grouped[key], dtype=torch.long)]
            modes.append(torch.stack([torch.mode(rows[:, j]).values
                                      for j in range(rows.size(1))]))
            parts = [F.one_hot(rows[:, j], num_classes=width).float().mean(0)
                     for j, width in enumerate(BOND_DIMS)]
            compositions.append(torch.cat(parts))
        weights.append(float(len(grouped[key])))
    return (
        coarse_edge_index,
        torch.stack(modes).long() if edge_attr is not None else None,
        torch.stack(compositions).float() if edge_attr is not None else None,
        torch.tensor(weights, dtype=torch.float32),
    )


def copy_graph_level_attributes(source: Data, target: Data,
                                n_fine: int, n_edges: int) -> None:
    excluded = {"x", "edge_index", "edge_attr", "num_nodes", "cluster",
                "member_ptr", "member_index", "coarse_node_size",
                "atom_composition", "bond_composition", "edge_weight"}
    for key in source.keys():
        if key in excluded:
            continue
        value = source[key]
        # Peptides-func uses a ten-label graph target. Preserve it explicitly:
        # its leading dimension can coincidentally equal a molecule's node or
        # edge count, so shape alone is not a safe way to classify it.
        if key in {"y", "labels", "hash", "seq_len", "source_storage_format"}:
            target[key] = value.detach().cpu().clone() if isinstance(value, torch.Tensor) else value
            continue
        # Do not silently carry fine-resolution node/edge tensors into the
        # coarse graph. Graph labels such as [1,10] are preserved.
        if isinstance(value, torch.Tensor) and value.ndim > 0:
            if value.size(0) in {n_fine, n_edges} and value.size(0) != 1:
                continue
            value = value.detach().cpu().clone()
        target[key] = value


def coarsen_graph(data: Data, retain_ratio: float, verbose: bool) -> Data:
    x = validate_categorical(data.x, ATOM_DIMS, "x")
    edge_index = data.edge_index.long().cpu()
    n_fine = int(data.num_nodes)
    if n_fine != x.size(0):
        raise ValueError(f"num_nodes={n_fine} but x has {x.size(0)} rows")
    embeddings = categorical_one_hot(x, ATOM_DIMS)
    info = hierarchical_merge(
        embeddings=embeddings,
        edge_index=edge_index,
        n_nodes=n_fine,
        merge_ratio=retain_ratio,
        verbose=verbose,
        logger=None if verbose else QuietLogger(),
    )
    cluster, clusters = assignment_from_info(info, n_fine)
    coarse_x, atom_composition = aggregate_nodes(x, clusters)
    coarse_ei, coarse_ea, bond_composition, edge_weight = aggregate_edges(
        edge_index, getattr(data, "edge_attr", None), cluster
    )

    sizes = torch.tensor([len(m) for m in clusters], dtype=torch.long)
    member_ptr = torch.zeros(len(clusters) + 1, dtype=torch.long)
    member_ptr[1:] = torch.cumsum(sizes, dim=0)
    member_index = torch.tensor([v for members in clusters for v in members],
                                dtype=torch.long)

    out = Data(
        x=coarse_x,
        edge_index=coarse_ei,
        atom_composition=atom_composition,
        edge_weight=edge_weight,
        cluster=cluster,
        member_ptr=member_ptr,
        member_index=member_index,
        coarse_node_size=sizes,
        num_nodes=len(clusters),
    )
    if coarse_ea is not None:
        out.edge_attr = coarse_ea
        out.bond_composition = bond_composition
    copy_graph_level_attributes(data, out, n_fine, edge_index.size(1))
    out.coarsening_method = "NOPE"
    out.requested_retain_ratio = float(retain_ratio)
    out.original_num_nodes = n_fine
    out.original_num_edges = int(edge_index.size(1))
    return out


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def split_files(source: Path) -> List[Path]:
    files = sorted(p for p in source.iterdir() if p.is_file() and p.suffix == ".pt")
    if not files:
        raise FileNotFoundError(f"No .pt files found in {source}")
    return files


def process_split(args: argparse.Namespace, fold: str) -> dict:
    source = args.data_dir / f"graphs_{fold}"
    output = args.data_dir / f"coarsened_{args.tag}_{fold}"
    if not source.is_dir():
        raise FileNotFoundError(f"Missing split directory: {source}")
    output.mkdir(parents=True, exist_ok=True)
    files = split_files(source)
    if args.limit is not None:
        files = files[:args.limit]

    stats = {
        "graphs": 0, "fine_nodes": 0, "coarse_nodes": 0,
        "fine_edges": 0, "coarse_edges": 0, "resumed_files": 0,
    }
    start = time.time()
    for index, src in enumerate(files, 1):
        dst = output / src.name
        if args.resume and dst.is_file():
            coarse = load_graph(dst)
            fine = load_graph(src)
            if (getattr(coarse, "coarsening_method", None) == "NOPE"
                    and abs(float(coarse.requested_retain_ratio) - args.retain_ratio) < 1e-12
                    and int(coarse.original_num_nodes) == int(fine.num_nodes)):
                stats["resumed_files"] += 1
                data, out = fine, coarse
            else:
                raise RuntimeError(f"Resume validation failed for {dst}")
        else:
            data = load_graph(src)
            out = coarsen_graph(data, args.retain_ratio, args.verbose_nope)
            torch.save(graph_for_save(out), dst)

        stats["graphs"] += 1
        stats["fine_nodes"] += int(data.num_nodes)
        stats["coarse_nodes"] += int(out.num_nodes)
        stats["fine_edges"] += int(data.edge_index.size(1))
        stats["coarse_edges"] += int(out.edge_index.size(1))
        if index == 1 or index % 100 == 0 or index == len(files):
            elapsed = time.time() - start
            print(f"[{fold}] {index}/{len(files)} graphs | {elapsed:.1f}s", flush=True)

    stats["global_retain_ratio"] = stats["coarse_nodes"] / max(1, stats["fine_nodes"])
    stats["source_directory"] = str(source.resolve())
    stats["output_directory"] = str(output.resolve())
    stats["seconds"] = time.time() - start
    return stats


def main() -> None:
    args = parse_args()
    validate_args(args)
    seed_everything(args.seed)
    manifest = {
        "method": "NOPE",
        "upstream_repository": "https://github.com/dazonglian/NOPE-main",
        "official_merge_module": "model/merge.py:hierarchical_merge",
        "retain_ratio": args.retain_ratio,
        "seed": args.seed,
        "tag": args.tag,
        "atom_feature_dims": list(ATOM_DIMS),
        "bond_feature_dims": list(BOND_DIMS),
        "splits": {},
    }
    for fold in args.folds:
        manifest["splits"][fold] = process_split(args, fold)

    manifest_path = args.data_dir / f"coarsened_{args.tag}_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"Saved manifest: {manifest_path.resolve()}")


if __name__ == "__main__":
    main()
