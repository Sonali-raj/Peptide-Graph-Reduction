#!/usr/bin/env python3
"""Resume-safe, multi-process train-only coarsening for CAMP/YADAMP.

Run the preflight before stopping an existing worker. Each graph is saved
individually, so interrupted jobs can resume without repeating completed work.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

from run_amp_batch import atomic_save, coarsen_one, featurize, np_nodes, source_module


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--method", choices=("gw_kgc", "gb_cgnn"), required=True)
    p.add_argument("--dataset", choices=("CAMP", "YADAMP"), required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--out", type=Path, default=Path("runs/amp_two_dataset_methods"))
    p.add_argument("--scal-root", type=Path, default=Path("/home/sonali/my_conda_project/Application/Coarsening/repositories/SCAL-original"))
    p.add_argument("--gw-root", type=Path, default=Path("/home/sonali/my_conda_project/Application/Coarsening/repositories/GW-Graph-Coarsening"))
    p.add_argument("--nope-root", type=Path, default=Path("/home/sonali/my_conda_project/Application/Coarsening/repositories/NOPE-main"))
    p.add_argument("--retain-ratio", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--preflight-only", action="store_true")
    a = p.parse_args()
    if a.workers < 1 or not 0 < a.retain_ratio <= 1:
        p.error("workers must be positive and retain-ratio in (0,1]")
    return a


_module = _backend = _args = None


def init_worker(a):
    global _module, _backend, _args
    import numpy as np
    import torch
    torch.set_num_threads(1)
    np.random.seed(a.seed)
    _args = a
    _module = source_module(a.method, a)
    _backend = _module.load_official_kgc(a.gw_root) if a.method == "gw_kgc" else None


def do_graph(task):
    index, graph, target = task
    import torch
    if target.exists():
        saved = torch.load(target, map_location="cpu", weights_only=False)
    else:
        saved = coarsen_one(_args.method, _module, _backend, graph, _args)
        if saved["hash"] != graph["hash"] or not 1 <= np_nodes(saved) <= len(graph["node_feats"]):
            raise ValueError(f"Invalid coarsening of graph {index}")
        atomic_save(saved, target)
    if saved["hash"] != graph["hash"] or not 1 <= np_nodes(saved) <= len(graph["node_feats"]):
        raise ValueError(f"Invalid cached graph {index}: {target}")
    return index, saved


def main():
    import torch
    a = parse()
    root = a.out / a.method / a.dataset
    original = torch.load(a.out / "input" / a.dataset / "train.pt",
                          map_location="cpu", weights_only=False)
    if a.preflight_only:
        init_worker(a)
        # Isolated sample output cannot be mistaken for a completed dataset.
        sample = coarsen_one(a.method, _module, _backend, original[0], a)
        featurize(original[0], sample)
        print(f"PREFLIGHT OK {a.method}/{a.dataset}: {len(original[0]['node_feats'])} nodes", flush=True)
        return
    final = root / "coarsened_train_val.pt"
    if final.exists():
        saved = torch.load(final, map_location="cpu", weights_only=False)
        if "train" in saved and len(saved["train"]) == len(original) and all(
            c["hash"] == g["hash"] for c, g in zip(saved["train"], original)
        ):
            print(f"SKIP complete {a.method}/{a.dataset}", flush=True)
            return
        raise ValueError(f"Existing incomplete cache needs review: {final}")
    root.mkdir(parents=True, exist_ok=True)
    checkpoint = root / "train_checkpoint.pt"
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if len(saved) == len(original) and all(c["hash"] == g["hash"] for c, g in zip(saved, original)):
            atomic_save({"train": saved}, final)
            print(f"RESTORED complete train checkpoint {a.method}/{a.dataset}", flush=True)
            return
        raise ValueError(f"Existing incomplete checkpoint needs review: {checkpoint}")
    tasks = [(i, g, root / "train_graphs" / f"{i:06d}.pt") for i, g in enumerate(original)]
    completed = [None] * len(tasks)
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers,
            initializer=init_worker, initargs=(a,)) as pool:
        pending = {pool.submit(do_graph, task): task[0] for task in tasks}
        for future in concurrent.futures.as_completed(pending):
            i, graph = future.result()
            completed[i] = graph
            done = sum(x is not None for x in completed)
            if done % 50 == 0 or done == len(tasks):
                print(f"{a.dataset}/{a.method}: {done}/{len(tasks)} train", flush=True)
    atomic_save(completed, checkpoint)
    atomic_save({"train": completed}, final)
    print(f"DONE {a.method}/{a.dataset}: train-only cache ready", flush=True)


if __name__ == "__main__":
    main()
