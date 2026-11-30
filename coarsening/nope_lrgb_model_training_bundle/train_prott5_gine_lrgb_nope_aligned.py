#!/usr/bin/env python3
"""Domain-aligned Frozen ProtT5 + GINE for NOPE LRGB Peptides-func.

This is a separate NOPE adapter built on ``train_prott5_gine_lrgb_scal_vn.py``.
The validated companion trainer remains unchanged.

Default NOPE protocol
------------------------
* training: NOPE-coarsened Fold1;
* validation/model selection: original Fold2;
* final evaluation: original Test.

The original nine LRGB atom columns are categorical IDs. Summing them as
``X_c = C X`` produces a domain mismatch: a sum of category IDs is not a new
category. This trainer uses one shared atom-composition representation instead:

* an original atom is the concatenation of its nine categorical one-hot vectors;
* a NOPE supernode is the mean of those same one-hot vectors over its members.

Thus original nodes and coarse nodes enter the same atom encoder. Original
bond attributes and reconstructed NOPE coarse-bond compositions share a 14-D
layout (13 bond-category components plus log2(1 + multiplicity)), so one shared
edge encoder is used. ``--original-train-fraction`` can optionally add a deterministic
subset of original Fold1 graphs as domain-alignment examples; its default is
zero, preserving the requested coarse-train/original-validation protocol.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.data import Data
from torch_geometric.nn import GINEConv, global_add_pool
from tqdm import tqdm


BASE_FILE = Path(__file__).with_name("train_prott5_gine_lrgb_scal_vn.py")
if not BASE_FILE.exists():
    raise FileNotFoundError(
        f"Required companion file is missing: {BASE_FILE}\n"
        "Place this NOPE adapter beside train_prott5_gine_lrgb_scal_vn.py."
    )

spec = importlib.util.spec_from_file_location("lrgb_scal_vn_base_aligned", BASE_FILE)
if spec is None or spec.loader is None:
    raise RuntimeError(f"Could not load companion trainer: {BASE_FILE}")
base = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = base
spec.loader.exec_module(base)

try:
    from ogb.utils.features import get_atom_feature_dims
except ImportError as exc:
    raise RuntimeError("This trainer requires ogb: python -m pip install ogb") from exc


ATOM_FEATURE_DIMS = tuple(int(value) for value in get_atom_feature_dims())
ATOM_COMPOSITION_DIM = sum(ATOM_FEATURE_DIMS)
DEFAULT_NOPE_TAG = "NOPE_r0p5_s42"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--modes", nargs="+", choices=("original", "nope"),
        default=("nope",),
    )
    parser.add_argument("--nope-tag", default=DEFAULT_NOPE_TAG)
    parser.add_argument("--prot-model", default="Rostlab/prot_t5_xl_uniref50")
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--prot-batch-size", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--original-train-fraction", type=float, default=0.0,
        help=(
            "Optional fraction of original Fold1 graphs appended to coarse Fold1. "
            "Use 0.0 for the strict coarse-train/original-validation protocol."
        ),
    )
    parser.add_argument(
        "--resume-best", action="store_true",
        help="Continue from saved best weights with a fresh optimizer.",
    )
    parser.add_argument("--rebuild-prot-cache", action="store_true")
    parser.add_argument("--retrain-existing", action="store_true")
    parser.add_argument(
        "--preflight", action="store_true",
        help="Validate metadata, graphs, manifests, hashes, and labels; do not train.",
    )
    parser.add_argument(
        "--smoke-test", action="store_true",
        help="Use at most 256/128/128 retained graphs and at most three epochs.",
    )
    args = parser.parse_args()
    if len(set(args.modes)) != len(args.modes):
        parser.error("--modes must not contain duplicates")
    if not 0.0 <= args.original_train_fraction <= 1.0:
        parser.error("--original-train-fraction must be between 0 and 1")
    if args.metadata_dir is None:
        args.metadata_dir = args.data_dir / "lrgb_sequence_metadata"
    # Companion utilities use this generic tag attribute to resolve
    # coarsened_<tag>_<fold> paths and cache argument metadata.
    args.scal_tag = args.nope_tag
    if args.smoke_test:
        args.epochs = min(args.epochs, 3)
        args.patience = min(args.patience, 3)
    return args


def atom_composition(
    fine_node_features, assignments: np.ndarray, output_nodes: int
) -> torch.Tensor:
    """Return mean categorical compositions using one shared feature space."""
    values = base.numpy_value(fine_node_features)
    if values.ndim != 2 or values.shape[1] != len(ATOM_FEATURE_DIMS):
        raise RuntimeError(
            f"Expected atom features [N,{len(ATOM_FEATURE_DIMS)}], got {values.shape}"
        )
    categories = np.rint(values).astype(np.int64)
    if not np.allclose(values, categories):
        raise RuntimeError("Fine atom features must contain categorical integer IDs")
    assignments = np.asarray(assignments, dtype=np.int64).reshape(-1)
    if assignments.size != categories.shape[0]:
        raise RuntimeError("Assignment length does not match the fine node count")
    if assignments.size and (
        assignments.min() < 0 or assignments.max() >= output_nodes
    ):
        raise RuntimeError("NOPE assignments contain an invalid supernode index")

    assignment_tensor = torch.from_numpy(assignments)
    mass = torch.bincount(assignment_tensor, minlength=output_nodes).float()
    if torch.any(mass <= 0):
        raise RuntimeError("Every output node must contain at least one fine node")
    pieces = []
    for column, cardinality in enumerate(ATOM_FEATURE_DIMS):
        column_values = torch.from_numpy(categories[:, column])
        if column_values.numel() and (
            int(column_values.min()) < 0
            or int(column_values.max()) >= cardinality
        ):
            raise RuntimeError(
                f"Atom feature {column} outside [0,{cardinality - 1}]"
            )
        one_hot = F.one_hot(column_values, num_classes=cardinality).float()
        sums = torch.zeros((output_nodes, cardinality), dtype=torch.float32)
        sums.index_add_(0, assignment_tensor, one_hot)
        pieces.append(sums / mass[:, None])
    return torch.cat(pieces, dim=1)


base_fine_graph_data = base.fine_graph_data


def verify_nope_manifest(data_dir: Path, tag: str) -> dict:
    path = data_dir / f"coarsened_{tag}_manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing NOPE manifest: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if str(manifest.get("method", "")).upper() != "NOPE":
        raise RuntimeError(f"{path} is not a NOPE manifest")
    splits = set(manifest.get("splits", {}))
    if not {"Fold1", "Fold2", "Test"}.issubset(splits):
        raise RuntimeError(f"{path} must contain Fold1, Fold2, and Test")
    return manifest


def verify_nope_files(records, args, *, exhaustive: bool) -> dict:
    report = {
        "manifest": verify_nope_manifest(args.data_dir, args.nope_tag),
        "folds": {},
    }
    for fold in base.FOLDS:
        original_dir = args.data_dir / f"graphs_{fold}"
        coarse_dir = args.data_dir / f"coarsened_{args.nope_tag}_{fold}"
        original_count = base.count_pt_files(original_dir)
        coarse_count = base.count_pt_files(coarse_dir)
        expected = base.EXPECTED_FULL_COUNTS[fold]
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
                path = base.graph_path(
                    args.data_dir,
                    fold,
                    record["local_index"],
                    "original" if representation == "original" else "scal_vn",
                    args.nope_tag,
                )
                graph = torch.load(path, map_location="cpu", weights_only=False)
                if not np.array_equal(
                    base.labels_from_graph(graph), record["labels"]
                ):
                    raise RuntimeError(f"Label/order mismatch in {path}")
                expected_hash = f"{fold}_{record['local_index']:06d}"
                if graph.get("hash") != expected_hash:
                    raise RuntimeError(f"Hash mismatch in {path}")
            checked += 1
        report["folds"][fold] = {
            "original_files": original_count,
            "nope_files": coarse_count,
            "model_representation": (
                "NOPE" if fold == "Fold1" else "original"
            ),
            "records_checked": checked,
        }
    return report


def _coarse_bond_features(fine: dict, coarse: dict) -> np.ndarray:
    """Aggregate original categorical bonds onto saved NOPE coarse edges."""
    fine_edges = base.numpy_value(fine["edge_index"], np.int64)
    bond_parts = base.bond_one_hot(fine["edge_attr"])
    assignments = base.numpy_value(coarse["cluster"], np.int64).reshape(-1)
    coarse_edges = base.numpy_value(coarse["edge_index"], np.int64)
    coarse_nodes = base.numpy_value(coarse["node_feats"]).shape[0]
    if assignments.size != base.numpy_value(fine["node_feats"]).shape[0]:
        raise RuntimeError("NOPE cluster length does not match the fine node count")

    grouped = {}
    for edge_id in range(fine_edges.shape[1]):
        source = int(assignments[int(fine_edges[0, edge_id])])
        target = int(assignments[int(fine_edges[1, edge_id])])
        if source == target:
            continue
        key = (source, target)
        if key not in grouped:
            grouped[key] = [np.zeros(bond_parts.shape[1], dtype=np.float64), 0]
        grouped[key][0] += bond_parts[edge_id]
        grouped[key][1] += 1

    saved_keys = [
        (int(coarse_edges[0, index]), int(coarse_edges[1, index]))
        for index in range(coarse_edges.shape[1])
    ]
    if set(saved_keys) != set(grouped):
        raise RuntimeError("NOPE coarse edges disagree with clustered molecular bonds")
    features = []
    for key in saved_keys:
        total, count = grouped[key]
        composition = total / float(count)
        features.append(
            np.concatenate((composition, [math.log2(1.0 + float(count))]))
        )
    width = sum(base.BOND_FEATURE_DIMS) + 1
    return (
        np.asarray(features, dtype=np.float32).reshape(-1, width)
        if features else np.empty((0, width), dtype=np.float32)
    )


def base_nope_coarse_graph_data(
    fine: dict, coarse: dict, prot: torch.Tensor
) -> Data:
    if str(coarse.get("coarsening_method", "")).upper() != "NOPE":
        raise RuntimeError("Coarsened graph was not produced by NOPE")
    nodes = base.numpy_value(coarse["node_feats"], np.float32)
    assignments = base.numpy_value(coarse["cluster"], np.int64).reshape(-1)
    if assignments.size != base.numpy_value(fine["node_feats"]).shape[0]:
        raise RuntimeError("NOPE cluster length does not match original node count")
    if assignments.size and (
        assignments.min() < 0 or assignments.max() >= nodes.shape[0]
    ):
        raise RuntimeError("NOPE cluster contains an invalid coarse-node index")
    mass = np.bincount(assignments, minlength=nodes.shape[0]).astype(np.float32)
    saved_mass = base.numpy_value(coarse["coarse_node_size"], np.float32).reshape(-1)
    if not np.array_equal(mass, saved_mass):
        raise RuntimeError("NOPE coarse_node_size disagrees with the cluster mapping")
    edge_index = base.numpy_value(coarse["edge_index"], np.int64)
    edge_features = _coarse_bond_features(fine, coarse)
    return Data(
        x=torch.from_numpy(nodes),
        edge_index=torch.from_numpy(edge_index),
        edge_attr=torch.from_numpy(edge_features),
        node_mass=torch.from_numpy(mass[:, None]),
        y=torch.from_numpy(base.labels_from_graph(coarse)).view(1, -1),
        prot=prot.view(1, -1),
    )


def fine_graph_data(graph: dict, prot: torch.Tensor) -> Data:
    checked = base_fine_graph_data(graph, prot)
    node_count = checked.x.shape[0]
    checked.x = atom_composition(
        graph["node_feats"], np.arange(node_count, dtype=np.int64), node_count
    )
    return checked


def nope_coarse_graph_data(fine: dict, coarse: dict, prot: torch.Tensor) -> Data:
    checked = base_nope_coarse_graph_data(fine, coarse, prot)
    assignments = base.numpy_value(coarse["cluster"], np.int64).reshape(-1)
    checked.x = atom_composition(
        fine["node_feats"], assignments, checked.x.shape[0]
    )
    return checked


def _chosen_records(records, fold: str, args):
    chosen = records[fold]
    if args.smoke_test:
        chosen = chosen[: {"Fold1": 256, "Fold2": 128, "Test": 128}[fold]]
    return chosen


def _load_representation(records, fold: str, representation: str, args, embedding_lookup):
    raw_cache = {}
    dataset = []
    description = f"Loading {representation} {fold}"
    for record in tqdm(records, desc=description):
        local_index = record["local_index"]
        fine_path = base.graph_path(
            args.data_dir, fold, local_index, "original", args.nope_tag
        )
        fine = torch.load(fine_path, map_location="cpu", weights_only=False)
        if not np.array_equal(base.labels_from_graph(fine), record["labels"]):
            raise RuntimeError(f"Metadata/graph label mismatch in {fine_path}")
        prot = embedding_lookup[record["global_index"]]
        if representation.startswith("original"):
            fine = base.ensure_fine_edge_attr(
                fine, args.data_dir, fold, local_index, raw_cache
            )
            graph = fine_graph_data(fine, prot)
        else:
            fine = base.ensure_fine_edge_attr(
                fine, args.data_dir, fold, local_index, raw_cache
            )
            coarse_path = base.graph_path(
                args.data_dir, fold, local_index, "scal_vn", args.nope_tag
            )
            coarse = torch.load(coarse_path, map_location="cpu", weights_only=False)
            if not np.array_equal(base.labels_from_graph(coarse), record["labels"]):
                raise RuntimeError(f"Metadata/graph label mismatch in {coarse_path}")
            graph = nope_coarse_graph_data(fine, coarse, prot)
        dataset.append(graph)
    return dataset


def build_dataset(records, fold: str, mode: str, args, embedding_lookup) -> list[Data]:
    chosen = _chosen_records(records, fold, args)
    if mode == "original":
        return _load_representation(
            chosen, fold, "original", args, embedding_lookup
        )

    # Corrected target-domain protocol: only Fold1 is coarsened.
    if fold in ("Fold2", "Test"):
        return _load_representation(
            chosen, fold, "original", args, embedding_lookup
        )

    coarse_dataset = _load_representation(
        chosen, fold, "nope", args, embedding_lookup
    )
    fraction = args.original_train_fraction
    if fraction <= 0:
        return coarse_dataset

    count = max(1, int(round(fraction * len(chosen))))
    generator = np.random.default_rng(args.seed)
    selected_positions = np.sort(
        generator.choice(len(chosen), size=count, replace=False)
    )
    selected_records = [chosen[int(position)] for position in selected_positions]
    print(
        f"Adding {len(selected_records)} original Fold1 graphs "
        f"({fraction:.1%}) for domain alignment."
    )
    original_subset = _load_representation(
        selected_records, fold, "original-mix", args, embedding_lookup
    )
    return coarse_dataset + original_subset


class ProtT5CompositionGINE(nn.Module):
    """Shared atom-composition/edge encoders plus frozen ProtT5 fusion."""

    def __init__(self, prot_dim: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.node_encoder = nn.Sequential(
            nn.Linear(ATOM_COMPOSITION_DIM, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
        )
        self.edge_encoder = nn.Linear(
            sum(base.BOND_FEATURE_DIMS) + 1, hidden
        )
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(layers):
            mlp = nn.Sequential(
                nn.Linear(hidden, 2 * hidden),
                nn.ReLU(),
                nn.Dropout(dropout),
                nn.Linear(2 * hidden, hidden),
            )
            self.convs.append(GINEConv(mlp, edge_dim=hidden))
            self.norms.append(nn.BatchNorm1d(hidden))
        self.prot_projection = nn.Sequential(
            nn.LayerNorm(prot_dim),
            nn.Linear(prot_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.head = nn.Sequential(
            nn.Linear(3 * hidden, 2 * hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, len(base.LABEL_COLUMNS)),
        )
        self.dropout = dropout

    def forward(self, data):
        hidden = self.node_encoder(data.x)
        edge = self.edge_encoder(data.edge_attr)
        for conv, norm in zip(self.convs, self.norms):
            update = norm(conv(hidden, data.edge_index, edge))
            hidden = hidden + F.dropout(
                F.relu(update), p=self.dropout, training=self.training
            )
        graph_sum = global_add_pool(hidden * data.node_mass, data.batch)
        total_mass = global_add_pool(data.node_mass, data.batch).clamp_min(1.0)
        graph_mean = graph_sum / total_mass
        protein = self.prot_projection(data.prot)
        return self.head(torch.cat((graph_mean, graph_sum, protein), dim=-1))


def result_path(args, mode: str) -> Path:
    if mode == "original":
        name = "aligned_original"
    else:
        fraction = str(args.original_train_fraction).replace(".", "p")
        name = f"aligned_{args.nope_tag.lower()}_origmix{fraction}"
    return args.out_dir / name / "results.json"


def load_completed(args, mode: str, digest: str):
    path = result_path(args, mode)
    if args.retrain_existing or not path.exists():
        return None
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    critical = (
        "seed", "epochs", "patience", "batch_size", "hidden_dim", "layers",
        "dropout", "lr", "weight_decay", "prot_model", "smoke_test",
        "nope_tag", "original_train_fraction",
    )
    if saved.get("dataset_digest") != digest or saved.get("mode") != mode:
        return None
    if any(
        saved.get("args", {}).get(key) != getattr(args, key) for key in critical
    ):
        return None
    print(f"Reusing completed {mode} result: {path}")
    return saved


base_train_mode = base.train_mode


def train_mode(records, mode, args, embedding_lookup, prot_dim, digest, audit):
    result = base_train_mode(
        records, mode, args, embedding_lookup, prot_dim, digest, audit
    )
    result["model"] = "Frozen ProtT5-XL + domain-aligned composition GINE"
    result["split_protocol"] = (
        "NOPE Fold1 training; original Fold2 validation; original Test"
        if mode == "nope" else "Fold1/Fold2/Test original"
    )
    result["alignment_correction"] = {
        "node_representation": (
            "shared 174-D categorical atom composition; original atoms are "
            "one-hot and supernodes are mean member compositions"
        ),
        "validation_representation": "original Fold2",
        "test_representation": "original Test",
        "original_train_fraction": args.original_train_fraction,
    }
    result["graph_definition"] = {
        "node": "shared categorical atom-composition encoder",
        "edge": "shared 13-D bond composition + log2(1 + multiplicity)",
        "readout": "original-node-mass-weighted mean and sum",
        "prot": "frozen ProtT5 mean embedding excluding EOS",
    }
    result["coarsening_method"] = "NOPE"
    result_path(args, mode).write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result


def save_comparison(results, args) -> Path:
    path = args.out_dir / "comparison_aligned_nope.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "mode", "original_train_fraction", "best_epoch", "best_val_mAP",
        "test_mAP", "test_mean_AUROC", "test_f1_micro_at_0_5",
        "test_f1_macro_at_0_5", "training_minutes",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for result in results:
            test = result["test_metrics"]
            writer.writerow({
                "mode": result["mode"],
                "original_train_fraction": args.original_train_fraction,
                "best_epoch": result["best_epoch"],
                "best_val_mAP": result["best_val_mAP"],
                "test_mAP": test["mean_average_precision"],
                "test_mean_AUROC": test["mean_auroc"],
                "test_f1_micro_at_0_5": test["f1_micro_at_0_5"],
                "test_f1_macro_at_0_5": test["f1_macro_at_0_5"],
                "training_minutes": result["training_minutes"],
            })
    return path


# Inject only the corrected components into the already validated training,
# cache, loss, metric, checkpoint, and audit pipeline.
base.parse_args = parse_args
base.ProtT5AtomGINE = ProtT5CompositionGINE
base.fine_graph_data = fine_graph_data
base.verify_manifest = verify_nope_manifest
base.verify_files = verify_nope_files
base.scal_coarse_graph_data = nope_coarse_graph_data
base.build_dataset = build_dataset
base.result_path = result_path
base.load_completed = load_completed
base.train_mode = train_mode
base.save_comparison = save_comparison


if __name__ == "__main__":
    base.main()
