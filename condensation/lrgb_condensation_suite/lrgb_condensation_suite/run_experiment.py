#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from lrgb_condensation.condense import METHODS, run_condensation
from lrgb_condensation.data import (
    attach_global_indices, attach_prott5, load_all, load_condensed,
    load_prott5_cache, save_condensed,
)
from lrgb_condensation.train import train_one


def parser():
    p = argparse.ArgumentParser(description="Condense LRGB Peptides-func and evaluate four GNNs")
    p.add_argument("--method", required=True, choices=sorted(METHODS))
    p.add_argument("--data-dir", type=Path, default=Path("/home/sonali/my_conda_project/Application/Coarsening/data"))
    p.add_argument("--metadata-dir", type=Path, default=None)
    p.add_argument("--prott5-cache", type=Path, default=Path("/home/sonali/my_conda_project/Application/esm2_gine_peptides_func/runs/prott5_full_seed42/Rostlab_prot_t5_xl_uniref50.pt"))
    p.add_argument("--out-root", type=Path, default=Path("runs/condensation"))
    p.add_argument("--ratio", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--models", nargs="+", default=["GCN", "GAT", "GINE", "ProtT5_GINE"])
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--layers", type=int, default=6)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--patience", type=int, default=30)
    p.add_argument("--min-delta", type=float, default=1e-4)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--eval-batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--condense-steps", type=int, default=200)
    p.add_argument("--condense-lr", type=float, default=1e-2)
    p.add_argument("--condense-batch-size", type=int, default=32)
    p.add_argument("--kernel-real-samples", type=int, default=512)
    p.add_argument("--kernel-synthetic-samples", type=int, default=256)
    p.add_argument("--kernel-sigma", type=float, default=2.0)
    p.add_argument("--kernel-ridge", type=float, default=1e-3)
    p.add_argument("--mirage-height", type=int, default=3)
    p.add_argument("--ssl-steps", type=int, default=200)
    p.add_argument("--ssl-lr", type=float, default=1e-3)
    p.add_argument("--ssl-temperature", type=float, default=0.2)
    p.add_argument("--sgdc-farthest-centers", type=int, default=512)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--reuse-condensed", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    return p


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    args = parser().parse_args()
    set_seed(args.seed)
    if args.smoke_test:
        args.epochs, args.patience = 2, 2
        args.condense_steps = min(args.condense_steps, 2)
        args.ssl_steps = min(args.ssl_steps, 2)
        args.kernel_real_samples = min(args.kernel_real_samples, 64)
    device = torch.device(args.device)
    metadata_dir = args.metadata_dir or args.data_dir / "lrgb_sequence_metadata"
    tag = f"{args.method}_r{str(args.ratio).replace('.', 'p')}_s{args.seed}"
    out_dir = args.out_root / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    splits, audit = load_all(args.data_dir, args.smoke_test)
    attach_global_indices(splits, metadata_dir)
    lookup = load_prott5_cache(args.prott5_cache)
    attach_prott5(splits, lookup)
    condensed_path = out_dir / "condensed_fold1.pt"
    if args.reuse_condensed and condensed_path.exists():
        condensed = load_condensed(condensed_path)
        stats = {"reused": True, "condensed_graphs": len(condensed),
                 "condensed_nodes": sum(g.num_nodes for g in condensed)}
        history = []
    else:
        condensed, history, stats = run_condensation(args.method, splits["Fold1"], args.ratio, args, device)
        save_condensed(condensed, condensed_path)
    (out_dir / "condensation_history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    manifest = {
        "method": args.method, "seed": args.seed, "audit": audit,
        "condensation": stats,
        "ratio_definition": "condensed Fold1 total nodes / original Fold1 total nodes",
        "split_protocol": "condensed Fold1 train; original Fold2 validation; original Test",
        "prott5_policy": "synthetic/selected graph-level ProtT5 vector in condensed train; real frozen vectors in original validation/test",
        "models": args.models,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    results = []
    for model_name in args.models:
        print("\n" + "=" * 80 + f"\nTRAINING {model_name} ON {args.method.upper()} CONDENSED FOLD1\n" + "=" * 80)
        result = train_one(model_name, condensed, splits["Fold2"], splits["Test"], args,
                           out_dir / model_name, device)
        results.append(result)
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    rows = [{"method": args.method, "model": r["model"], "best_epoch": r["best_epoch"],
             "val_mean_auprc": r["validation"]["mean_auprc"],
             "test_mean_auprc": r["test"]["mean_auprc"],
             "test_mean_auroc": r["test"]["mean_auroc"],
             "test_f1_micro": r["test"]["f1_micro"],
             "training_seconds": r["training_seconds"]} for r in results]
    with (out_dir / "all_models_results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys()); writer.writeheader(); writer.writerows(rows)
    print(f"\nCompleted. Summary: {out_dir / 'all_models_results.csv'}")


if __name__ == "__main__":
    main()
