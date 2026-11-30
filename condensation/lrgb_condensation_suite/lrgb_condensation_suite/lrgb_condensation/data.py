from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch_geometric.data import Data
from tqdm import tqdm

FOLDS = ("Fold1", "Fold2", "Test")
EXPECTED = {"Fold1": 10873, "Fold2": 2331, "Test": 2331}


@dataclass(frozen=True)
class GraphIdentity:
    fold: str
    local_index: int
    global_index: int


def _files(folder: Path) -> list[Path]:
    paths = sorted(folder.glob("*.pt"))
    if not paths:
        raise FileNotFoundError(f"No .pt graphs found in {folder}")
    return paths


def _as_data(obj) -> Data:
    if isinstance(obj, Data):
        return obj
    if isinstance(obj, dict):
        aliases = {
            "node_feat": "x", "node_features": "x", "edges": "edge_index",
            "edge_feat": "edge_attr", "label": "y", "labels": "y",
        }
        payload = {aliases.get(k, k): v for k, v in obj.items()}
        allowed = {k: v for k, v in payload.items() if isinstance(v, torch.Tensor)}
        data = Data(**allowed)
        for key in ("hash", "global_index", "local_index"):
            if key in obj:
                setattr(data, key, obj[key])
        return data
    raise TypeError(f"Unsupported graph object: {type(obj)!r}")


def _normalize(data: Data, path: Path) -> Data:
    if data.x is None or data.edge_index is None or data.y is None:
        raise ValueError(f"{path} must contain x, edge_index and y")
    data.x = data.x.long() if not data.x.is_floating_point() else data.x.float()
    data.edge_index = data.edge_index.long().contiguous()
    if data.edge_attr is None:
        data.edge_attr = torch.zeros((data.edge_index.size(1), 3), dtype=torch.long)
    data.edge_attr = (
        data.edge_attr.long() if not data.edge_attr.is_floating_point()
        else data.edge_attr.float()
    )
    data.y = data.y.float().view(-1)
    if data.y.numel() != 10:
        raise ValueError(f"{path}: expected 10 labels, got {data.y.numel()}")
    data.num_nodes = int(data.x.size(0))
    return data


def infer_local_index(path: Path, fallback: int) -> int:
    values = re.findall(r"\d+", path.stem)
    return int(values[-1]) if values else fallback


def load_fold(data_dir: Path, fold: str, limit: int | None = None) -> list[Data]:
    folder = data_dir / f"graphs_{fold}"
    paths = _files(folder)
    if limit:
        paths = paths[:limit]
    graphs = []
    for fallback, path in enumerate(tqdm(paths, desc=f"Loading original {fold}")):
        graph = _normalize(_as_data(torch.load(path, map_location="cpu", weights_only=False)), path)
        graph.local_index = int(getattr(graph, "local_index", infer_local_index(path, fallback)))
        graph.source_path = str(path)
        graphs.append(graph)
    return graphs


def audit_splits(splits: dict[str, list[Data]], smoke_test: bool) -> dict:
    report = {"folds": {}}
    for fold, graphs in splits.items():
        if not smoke_test and len(graphs) != EXPECTED[fold]:
            raise RuntimeError(f"{fold}: expected {EXPECTED[fold]} graphs, found {len(graphs)}")
        nodes = np.asarray([g.num_nodes for g in graphs], dtype=np.int64)
        report["folds"][fold] = {
            "graphs": len(graphs), "total_nodes": int(nodes.sum()),
            "mean_nodes": float(nodes.mean()), "min_nodes": int(nodes.min()),
            "max_nodes": int(nodes.max()),
        }
    return report


def load_all(data_dir: Path, smoke_test: bool = False) -> tuple[dict[str, list[Data]], dict]:
    limits = {"Fold1": 256, "Fold2": 128, "Test": 128} if smoke_test else {}
    splits = {fold: load_fold(data_dir, fold, limits.get(fold)) for fold in FOLDS}
    return splits, audit_splits(splits, smoke_test)


def attach_global_indices(splits: dict[str, list[Data]], metadata_dir: Path) -> None:
    """Attach official split global ids when metadata is present, else stable offsets."""
    split_file = metadata_dir / "lrgb_splits_peptides_func.json"
    mapping = {"Fold1": "train", "Fold2": "valid", "Test": "test"}
    if split_file.exists():
        raw = json.loads(split_file.read_text(encoding="utf-8"))
        for fold, graphs in splits.items():
            ids = raw[mapping[fold]][: len(graphs)]
            if len(ids) != len(graphs):
                raise RuntimeError(f"Insufficient official global ids for {fold}")
            for graph, global_id in zip(graphs, ids):
                graph.global_index = int(global_id)
        return
    offset = 0
    for fold in FOLDS:
        for graph in splits[fold]:
            graph.global_index = offset
            offset += 1


def load_prott5_cache(cache_path: Path) -> dict[int, torch.Tensor]:
    if not cache_path.exists():
        raise FileNotFoundError(
            f"Frozen ProtT5 cache not found: {cache_path}. Reuse the cache from the "
            "earlier LRGB ProtT5+GINE experiment."
        )
    saved = torch.load(cache_path, map_location="cpu", weights_only=False)
    if isinstance(saved, dict) and "embeddings" in saved:
        embeddings = saved["embeddings"].float()
        ids = saved.get("global_ids", torch.arange(len(embeddings))).long()
    elif isinstance(saved, torch.Tensor):
        embeddings = saved.float()
        ids = torch.arange(len(embeddings))
    else:
        raise ValueError(f"Unsupported ProtT5 cache format in {cache_path}")
    if embeddings.ndim != 2 or embeddings.size(1) != 1024:
        raise ValueError(f"Expected ProtT5 cache [N,1024], got {tuple(embeddings.shape)}")
    return {int(i): e for i, e in zip(ids.tolist(), embeddings)}


def attach_prott5(splits: dict[str, list[Data]], lookup: dict[int, torch.Tensor]) -> None:
    missing = []
    for fold in FOLDS:
        for graph in splits[fold]:
            idx = int(graph.global_index)
            if idx not in lookup:
                missing.append(idx)
            else:
                graph.prot_emb = lookup[idx].view(1, -1)
    if missing:
        raise RuntimeError(f"ProtT5 cache is missing {len(missing)} graph ids; first={missing[:5]}")


def clone_graph(graph: Data) -> Data:
    out = Data()
    for key, value in graph.to_dict().items():
        setattr(out, key, value.clone() if isinstance(value, torch.Tensor) else value)
    for key in ("local_index", "global_index", "source_path"):
        if hasattr(graph, key):
            setattr(out, key, getattr(graph, key))
    return out


def save_condensed(graphs: Iterable[Data], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(list(graphs), path)


def load_condensed(path: Path) -> list[Data]:
    graphs = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(graphs, list) or not graphs:
        raise ValueError(f"Invalid condensed graph list: {path}")
    return graphs

