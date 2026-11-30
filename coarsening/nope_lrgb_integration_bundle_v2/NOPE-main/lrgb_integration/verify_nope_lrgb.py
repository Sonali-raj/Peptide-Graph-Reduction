#!/usr/bin/env python3
"""Verify saved NOPE/LRGB graphs and split counts without training a model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import numpy as np


def load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def field(obj, name):
    if isinstance(obj, dict):
        aliases = {"x": "node_feats", "y": "labels"}
        return obj.get(name, obj.get(aliases.get(name, "")))
    return getattr(obj, name, None)


def n_nodes(obj):
    if isinstance(obj, dict):
        return int(np.asarray(obj["node_feats"]).shape[0])
    return int(obj.num_nodes)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--tag", default="NOPE_r0p5_s42")
    p.add_argument("--folds", nargs="+", default=["Fold1", "Fold2", "Test"])
    p.add_argument("--limit", type=int, default=None,
                   help="Verify only the first N files per split (for smoke tests).")
    args = p.parse_args()

    report = {"tag": args.tag, "splits": {}}
    for fold in args.folds:
        original_dir = args.data_dir / f"graphs_{fold}"
        coarse_dir = args.data_dir / f"coarsened_{args.tag}_{fold}"
        original = sorted(original_dir.glob("*.pt"))
        coarse = sorted(coarse_dir.glob("*.pt"))
        if args.limit is not None:
            original = original[:args.limit]
            coarse = coarse[:args.limit]
        if [p.name for p in original] != [p.name for p in coarse]:
            raise RuntimeError(f"Filename mismatch in {fold}")

        fine_nodes = coarse_nodes = 0
        for src, dst in zip(original, coarse):
            a, b = load(src), load(dst)
            marker = field(b, "coarsening_method")
            if marker != "NOPE":
                raise RuntimeError(f"Missing NOPE marker: {dst}")
            cluster = np.asarray(field(b, "cluster"))
            sizes = np.asarray(field(b, "coarse_node_size"))
            edge_index = np.asarray(field(b, "edge_index"))
            if int(cluster.size) != n_nodes(a):
                raise RuntimeError(f"Invalid cluster length: {dst}")
            if int(sizes.sum()) != n_nodes(a):
                raise RuntimeError(f"Membership size mismatch: {dst}")
            invalid_edge = (
                int(edge_index.max()) >= n_nodes(b)
                if edge_index.size
                else False
            )
            if invalid_edge:
                raise RuntimeError(f"Invalid coarse edge index: {dst}")
            fine_nodes += n_nodes(a)
            coarse_nodes += n_nodes(b)

        report["splits"][fold] = {
            "original_files": len(original),
            "coarsened_files": len(coarse),
            "fine_nodes": fine_nodes,
            "coarse_nodes": coarse_nodes,
            "global_retain_ratio": coarse_nodes / max(1, fine_nodes),
        }

    print(json.dumps(report, indent=2))
    print("VERIFICATION PASSED")


if __name__ == "__main__":
    main()
