#!/usr/bin/env python3
"""Aligned pure GCN+RWSE evaluation on NOPE LRGB Peptides-func.

This is a separate entry point built on ``train_gcn_rwse_lrgb_scal_vn.py``;
the original GCN file remains unchanged. For ``--modes nope`` it enforces:

* NOPE-coarsened Fold1 for training;
* original Fold2 for validation and checkpoint selection;
* original Test for final evaluation.

The companion GCN trainer supplies the shared categorical
atom-composition representation, 20-step RWSE, six-layer residual GCN, metrics,
checkpointing, and GraphGPS-style optimization settings. No ProtT5 branch and
no original-Fold1 mixing are used.
"""

from __future__ import annotations

import csv
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data
from tqdm import tqdm


BASE_FILE = Path(__file__).with_name("train_gcn_rwse_lrgb_scal_vn.py")
if not BASE_FILE.exists():
    raise FileNotFoundError(
        f"Required companion file is missing: {BASE_FILE}\n"
        "Place both GCN-RWSE files in the same directory."
    )

spec = importlib.util.spec_from_file_location("gcn_rwse_scal_vn_base", BASE_FILE)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not load companion GCN trainer: {BASE_FILE}")
base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
spec.loader.exec_module(base)


base_build_dataset = base.build_dataset
base_train_mode = base.train_mode


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--modes", nargs="+", choices=("original", "nope"), default=("nope",)
    )
    parser.add_argument("--nope-tag", default="NOPE_r0p5_s42")
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--hidden-dim", type=int, default=235)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--post-layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--wandb", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wandb-project", default="peptides-func")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--retrain-existing", action="store_true")
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if len(set(args.modes)) != len(args.modes):
        parser.error("--modes must not contain duplicates")
    if args.metadata_dir is None:
        args.metadata_dir = args.data_dir / "lrgb_sequence_metadata"
    if args.hidden_dim <= base.RWSE_DIM:
        parser.error(f"--hidden-dim must be greater than RWSE_DIM={base.RWSE_DIM}")
    if args.layers < 1 or args.post_layers < 1:
        parser.error("--layers and --post-layers must be positive")
    if args.warmup_epochs < 0 or args.warmup_epochs >= args.epochs:
        parser.error("--warmup-epochs must be in [0, epochs)")
    if args.smoke_test:
        args.epochs = min(args.epochs, 3)
        args.warmup_epochs = min(args.warmup_epochs, 1)
        if args.run_name is None:
            args.run_name = "gcn-rwse-nope-smoke"
    elif args.run_name is None:
        args.run_name = "gcn-rwse-nope-r0p5-s42"
    args.scal_tag = args.nope_tag
    return args


def verify_nope_manifest(data_dir: Path, tag: str) -> dict:
    path = data_dir / f"coarsened_{tag}_manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing NOPE manifest: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if str(manifest.get("method", "")).upper() != "NOPE":
        raise RuntimeError(f"{path} is not a NOPE manifest")
    if not {"Fold1", "Fold2", "Test"}.issubset(set(manifest.get("splits", {}))):
        raise RuntimeError(f"{path} must contain Fold1, Fold2, and Test")
    return manifest


def verify_nope_files(records, args, *, exhaustive: bool) -> dict:
    report = {
        "manifest": verify_nope_manifest(args.data_dir, args.nope_tag),
        "folds": {},
    }
    for fold in base.base.FOLDS:
        original_dir = args.data_dir / f"graphs_{fold}"
        coarse_dir = args.data_dir / f"coarsened_{args.nope_tag}_{fold}"
        original_count = base.base.count_pt_files(original_dir)
        coarse_count = base.base.count_pt_files(coarse_dir)
        expected = base.base.EXPECTED_FULL_COUNTS[fold]
        if original_count != expected or coarse_count != expected:
            raise RuntimeError(
                f"{fold}: expected {expected} files; found "
                f"original={original_count}, NOPE={coarse_count}"
            )
        selected = records[fold]
        if not exhaustive and len(selected) > 3:
            selected = [selected[0], selected[len(selected) // 2], selected[-1]]
        iterator = tqdm(selected, desc=f"Validating {fold}") if exhaustive else selected
        checked = 0
        for record in iterator:
            for representation in ("original", "nope"):
                path = base.base.graph_path(
                    args.data_dir,
                    fold,
                    record["local_index"],
                    "original" if representation == "original" else "scal_vn",
                    args.nope_tag,
                )
                graph = torch.load(path, map_location="cpu", weights_only=False)
                if not np.array_equal(
                    base.base.labels_from_graph(graph), record["labels"]
                ):
                    raise RuntimeError(f"Label/order mismatch in {path}")
                expected_hash = f"{fold}_{record['local_index']:06d}"
                if graph.get("hash") != expected_hash:
                    raise RuntimeError(f"Hash mismatch in {path}")
            checked += 1
        report["folds"][fold] = {
            "original_files": original_count,
            "nope_files": coarse_count,
            "model_representation": "NOPE" if fold == "Fold1" else "original",
            "records_checked": checked,
        }
    return report


def nope_coarse_graph_data(fine: dict, coarse: dict) -> Data:
    if str(coarse.get("coarsening_method", "")).upper() != "NOPE":
        raise RuntimeError("Coarsened graph was not produced by NOPE")
    assignments = base.base.numpy_value(coarse["cluster"], np.int64).reshape(-1)
    num_nodes = int(base.base.numpy_value(coarse["node_feats"]).shape[0])
    if assignments.size != base.base.numpy_value(fine["node_feats"]).shape[0]:
        raise RuntimeError("NOPE cluster length does not match original node count")
    if assignments.size and (
        assignments.min() < 0 or assignments.max() >= num_nodes
    ):
        raise RuntimeError("NOPE cluster contains an invalid coarse-node index")
    mass = np.bincount(assignments, minlength=num_nodes).astype(np.float32)
    saved_mass = base.base.numpy_value(
        coarse["coarse_node_size"], np.float32
    ).reshape(-1)
    if not np.array_equal(mass, saved_mass):
        raise RuntimeError("NOPE coarse_node_size disagrees with cluster mapping")
    edge_index = torch.from_numpy(
        base.base.numpy_value(coarse["edge_index"], np.int64)
    )
    edge_weight = base.base.numpy_value(
        coarse["edge_weight"], np.float32
    ).reshape(-1)
    if edge_weight.shape[0] != edge_index.shape[1]:
        raise RuntimeError("NOPE edge_weight length does not match edge_index")
    if edge_weight.size and (
        not np.isfinite(edge_weight).all() or np.any(edge_weight <= 0)
    ):
        raise RuntimeError("NOPE edge weights must be finite and positive")
    atom_comp = base.categorical_atom_composition(
        fine["node_feats"], assignments, num_nodes
    )
    return Data(
        x=atom_comp,
        rwse=base.compute_rwse(edge_index, num_nodes),
        edge_index=edge_index,
        edge_weight=torch.from_numpy(edge_weight),
        node_mass=torch.from_numpy(mass[:, None]),
        y=torch.from_numpy(base.base.labels_from_graph(coarse)).view(1, -1),
    )


def build_dataset(records, fold: str, mode: str, args):
    representation = mode
    if mode == "nope" and fold in ("Fold2", "Test"):
        representation = "original"
    return base_build_dataset(records, fold, representation, args)


def result_path(args, mode: str) -> Path:
    if mode == "original":
        name = "gcn_rwse_aligned_original"
    else:
        name = f"gcn_rwse_aligned_{args.nope_tag.lower()}_origmix0p0"
    return args.out_dir / name / "results.json"


def train_mode(records, mode: str, args, digest: str, audit: dict, wandb_run):
    result = base_train_mode(records, mode, args, digest, audit, wandb_run)
    result["model"] = "Aligned GCN + 20-step RWSE (no ProtT5)"
    result["split_protocol"] = (
        "NOPE Fold1 training; original Fold2 validation; original Test"
        if mode == "nope" else "Fold1/Fold2/Test original"
    )
    result["alignment_correction"] = {
        "node_representation": (
            "shared categorical atom composition; original atoms are one-hot "
            "and supernodes are mean member compositions"
        ),
        "validation_representation": "original Fold2",
        "test_representation": "original Test",
        "original_train_fraction": 0.0,
    }
    result["coarsening_method"] = "NOPE"
    result_path(args, mode).write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def save_comparison(results, args) -> Path:
    path = args.out_dir / "comparison_gcn_rwse_aligned_nope.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "mode", "best_epoch", "best_val_mAP", "test_mAP",
        "test_mean_AUROC", "test_f1_micro_at_0_5",
        "test_f1_macro_at_0_5", "test_exact_match_accuracy_at_0_5",
        "test_label_accuracy_at_0_5", "test_precision_micro_at_0_5",
        "test_recall_micro_at_0_5", "training_minutes",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            test = result["test_metrics"]
            writer.writerow({
                "mode": result["mode"],
                "best_epoch": result["best_epoch"],
                "best_val_mAP": result["best_val_mAP"],
                "test_mAP": test["mean_average_precision"],
                "test_mean_AUROC": test["mean_auroc"],
                "test_f1_micro_at_0_5": test["f1_micro_at_0_5"],
                "test_f1_macro_at_0_5": test["f1_macro_at_0_5"],
                "test_exact_match_accuracy_at_0_5": test[
                    "exact_match_accuracy_at_0_5"
                ],
                "test_label_accuracy_at_0_5": test[
                    "label_accuracy_at_0_5"
                ],
                "test_precision_micro_at_0_5": test[
                    "precision_micro_at_0_5"
                ],
                "test_recall_micro_at_0_5": test[
                    "recall_micro_at_0_5"
                ],
                "training_minutes": result["training_minutes"],
            })
    return path


base.base.verify_manifest = verify_nope_manifest
base.base.verify_files = verify_nope_files
base.coarse_graph_data = nope_coarse_graph_data
base.parse_args = parse_args
base.build_dataset = build_dataset
base.result_path = result_path
base.train_mode = train_mode
base.save_comparison = save_comparison


if __name__ == "__main__":
    base.main()
