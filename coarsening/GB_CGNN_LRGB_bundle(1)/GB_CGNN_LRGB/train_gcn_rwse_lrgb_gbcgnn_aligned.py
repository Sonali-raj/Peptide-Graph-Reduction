#!/usr/bin/env python3
"""Pure GCN + RWSE baseline for original and GB-CGNN LRGB Peptides-func.

This is a separate trainer. It does not modify or import any ProtT5 weights.
It reuses only the validated metadata/manifest utilities from the companion
``gbcgnn_lrgb_shared.py`` file, which must be in the same folder.

Protocol for ``--modes gbcgnn``
--------------------------------
* Fold1: 50%-retained GB-CGNN graphs (training)
* Fold2: original graphs (validation/model selection)
* Test: original, uncoarsened molecular graphs (final evaluation)

The supplied GraphGPS configuration uses ``Atom+RWSE``. A categorical OGB
AtomEncoder cannot directly consume GB-CGNN's continuous ``X_c = C X`` values.
For a compatible molecular adaptation, this script reconstructs a categorical
atom-composition vector for every supernode from the saved GB-CGNN assignments.
Original atoms are represented by the corresponding one-hot composition.
The atom-composition projection has 207 dimensions and 20-step RWSE is
projected to 28 dimensions, giving ``dim_inner=235``.

GCNConv does not consume vector bond embeddings. Original edges therefore use
unit weights and coarse edges use GB-CGNN's contracted ``edge_weight``. Readout is
an original-node-mass-weighted mean so that large and small supernodes do not
contribute equally merely because of coarsening.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_add_pool
from torch_geometric.transforms import AddRandomWalkPE
from tqdm import tqdm


BASE_FILE = Path(__file__).with_name("gbcgnn_lrgb_shared.py")
if not BASE_FILE.exists():
    raise FileNotFoundError(
        f"Required companion file is missing: {BASE_FILE}\n"
        "Place this file and gbcgnn_lrgb_shared.py together."
    )

spec = importlib.util.spec_from_file_location("lrgb_gbcgnn_base", BASE_FILE)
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
RWSE_STEPS = 20
RWSE_DIM = 28
DEFAULT_GBCGNN_TAG = "GBCGNN_PAPER_s42"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--modes", nargs="+", choices=("original", "gbcgnn"),
        default=("gbcgnn",),
    )
    parser.add_argument("--gbcgnn-tag", default=DEFAULT_GBCGNN_TAG)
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
    parser.add_argument(
        "--preflight", action="store_true",
        help="Validate all labels, hashes, graph counts, and manifest; do not train.",
    )
    parser.add_argument(
        "--smoke-test", action="store_true",
        help="Use at most 256/128/128 graphs and at most three epochs.",
    )
    args = parser.parse_args()
    if len(set(args.modes)) != len(args.modes):
        parser.error("--modes must not contain duplicates")
    if args.metadata_dir is None:
        args.metadata_dir = args.data_dir / "lrgb_sequence_metadata"
    if args.hidden_dim <= RWSE_DIM:
        parser.error(f"--hidden-dim must be greater than RWSE_DIM={RWSE_DIM}")
    if args.layers < 1 or args.post_layers < 1:
        parser.error("--layers and --post-layers must be positive")
    if args.warmup_epochs < 0 or args.warmup_epochs >= args.epochs:
        parser.error("--warmup-epochs must be in [0, epochs)")
    if args.smoke_test:
        args.epochs = min(args.epochs, 3)
        args.warmup_epochs = min(args.warmup_epochs, 1)
        if args.run_name is None:
            args.run_name = "gcn-rwse-gbcgnn-smoke"
    elif args.run_name is None:
        args.run_name = "gcn-rwse-gbcgnn-paper-s42-aligned"
    return args


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_all_graph_records(metadata_dir: Path):
    """Load all official LRGB split members; GCN does not require sequences."""
    base.download_metadata(metadata_dir)
    csv_path = metadata_dir / "peptides_func.csv"
    split_path = metadata_dir / "lrgb_splits_peptides_func.json"
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with split_path.open("r", encoding="utf-8") as handle:
        splits = json.load(handle)

    if len(rows) != 15535:
        raise RuntimeError(f"Expected 15,535 metadata rows, found {len(rows)}")
    missing = [name for name in base.LABEL_COLUMNS if name not in rows[0]]
    if missing:
        raise RuntimeError(f"Metadata is missing label columns: {missing}")

    records = {}
    digest = hashlib.sha256(b"lrgb-gcn-rwse-full-v1")
    for split_name, fold in base.SPLIT_TO_FOLD.items():
        global_ids = splits[split_name]
        expected = base.EXPECTED_FULL_COUNTS[fold]
        if len(global_ids) != expected:
            raise RuntimeError(
                f"{fold}: expected {expected} indices, found {len(global_ids)}"
            )
        fold_records = []
        for local_index, global_index in enumerate(global_ids):
            labels = np.asarray(
                [int(rows[global_index][name]) for name in base.LABEL_COLUMNS],
                dtype=np.float32,
            )
            fold_records.append({
                "local_index": local_index,
                "global_index": global_index,
                "labels": labels,
            })
            digest.update(f"{fold}\t{local_index}\t{global_index}\t".encode())
            digest.update(labels.tobytes())
        records[fold] = fold_records

    audit = {
        "full_samples": len(rows),
        "sample_policy": "all official LRGB Peptides-func split members",
        "folds": {fold: len(records[fold]) for fold in base.FOLDS},
        "retained_samples": sum(len(records[fold]) for fold in base.FOLDS),
        "excluded_samples": 0,
    }
    return records, audit, digest.hexdigest()


def categorical_atom_composition(
    fine_node_features, assignments: np.ndarray, coarse_nodes: int
) -> torch.Tensor:
    """Mean categorical one-hot composition for each original/coarse node."""
    values = base.numpy_value(fine_node_features)
    if values.ndim != 2 or values.shape[1] != len(ATOM_FEATURE_DIMS):
        raise RuntimeError(
            f"Expected atom features [N,{len(ATOM_FEATURE_DIMS)}], got {values.shape}"
        )
    rounded = np.rint(values).astype(np.int64)
    if not np.allclose(values, rounded):
        raise RuntimeError("Fine atom features must be categorical integer values")
    assignments = np.asarray(assignments, dtype=np.int64).reshape(-1)
    if assignments.size != rounded.shape[0]:
        raise RuntimeError("GB-CGNN assignment length does not match fine node count")
    if assignments.size and (
        assignments.min() < 0 or assignments.max() >= coarse_nodes
    ):
        raise RuntimeError("GB-CGNN assignments contain an invalid supernode index")

    assignment_tensor = torch.from_numpy(assignments)
    mass = torch.bincount(assignment_tensor, minlength=coarse_nodes).float()
    if torch.any(mass <= 0):
        raise RuntimeError("Every coarse node must contain at least one fine node")
    pieces = []
    for column, cardinality in enumerate(ATOM_FEATURE_DIMS):
        column_values = torch.from_numpy(rounded[:, column])
        if column_values.numel() and (
            int(column_values.min()) < 0 or int(column_values.max()) >= cardinality
        ):
            raise RuntimeError(
                f"Atom feature {column} outside [0,{cardinality - 1}]"
            )
        one_hot = F.one_hot(column_values, num_classes=cardinality).float()
        sums = torch.zeros((coarse_nodes, cardinality), dtype=torch.float32)
        sums.index_add_(0, assignment_tensor, one_hot)
        pieces.append(sums / mass[:, None])
    return torch.cat(pieces, dim=1)


RWSE_TRANSFORM = AddRandomWalkPE(walk_length=RWSE_STEPS, attr_name="rwse")


def compute_rwse(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    topology = Data(edge_index=edge_index, num_nodes=num_nodes)
    topology = RWSE_TRANSFORM(topology)
    rwse = topology.rwse.float()
    if rwse.shape != (num_nodes, RWSE_STEPS):
        raise RuntimeError(
            f"Expected RWSE [{num_nodes},{RWSE_STEPS}], got {tuple(rwse.shape)}"
        )
    if not torch.isfinite(rwse).all():
        raise RuntimeError("RWSE contains non-finite values")
    return rwse


def original_graph_data(graph: dict) -> Data:
    nodes = base.numpy_value(graph["node_feats"])
    edge_index = torch.from_numpy(
        base.numpy_value(graph["edge_index"], np.int64)
    )
    num_nodes = int(nodes.shape[0])
    assignments = np.arange(num_nodes, dtype=np.int64)
    atom_comp = categorical_atom_composition(nodes, assignments, num_nodes)
    return Data(
        x=atom_comp,
        rwse=compute_rwse(edge_index, num_nodes),
        edge_index=edge_index,
        edge_weight=torch.ones(edge_index.shape[1], dtype=torch.float32),
        node_mass=torch.ones((num_nodes, 1), dtype=torch.float32),
        y=torch.from_numpy(base.labels_from_graph(graph)).view(1, -1),
    )


def coarse_graph_data(fine: dict, coarse: dict) -> Data:
    # Reuse the validated GB-CGNN assignment, mass, edge, and feature-shape checks.
    checked = base.gbcgnn_coarse_graph_data(fine, coarse, torch.zeros(1))
    assignments = base.numpy_value(coarse["assignments"], np.int64).reshape(-1)
    num_nodes = checked.x.shape[0]
    atom_comp = categorical_atom_composition(
        fine["node_feats"], assignments, num_nodes
    )
    edge_weight = base.numpy_value(coarse["edge_weight"], np.float32).reshape(-1)
    if edge_weight.shape[0] != checked.edge_index.shape[1]:
        raise RuntimeError("GB-CGNN edge_weight length does not match edge_index")
    if edge_weight.size and (
        not np.isfinite(edge_weight).all() or np.any(edge_weight <= 0)
    ):
        raise RuntimeError("GB-CGNN edge weights must be finite and positive")
    return Data(
        x=atom_comp,
        rwse=compute_rwse(checked.edge_index, num_nodes),
        edge_index=checked.edge_index,
        edge_weight=torch.from_numpy(edge_weight),
        node_mass=checked.node_mass,
        y=checked.y,
    )


def build_dataset(records, fold: str, mode: str, args) -> list[Data]:
    chosen = records[fold]
    if args.smoke_test:
        chosen = chosen[: {"Fold1": 256, "Fold2": 128, "Test": 128}[fold]]
    dataset = []
    representation = (
        "original" if mode == "original" or fold in ("Fold2", "Test") else mode
    )
    for record in tqdm(chosen, desc=f"Loading {representation} {fold}"):
        index = record["local_index"]
        fine_path = base.graph_path(
            args.data_dir, fold, index, "original", args.gbcgnn_tag
        )
        fine = torch.load(fine_path, map_location="cpu", weights_only=False)
        if not np.array_equal(base.labels_from_graph(fine), record["labels"]):
            raise RuntimeError(f"Metadata/graph label mismatch in {fine_path}")
        if representation == "original":
            graph = original_graph_data(fine)
        else:
            coarse_path = base.graph_path(
                args.data_dir, fold, index, "gbcgnn", args.gbcgnn_tag
            )
            coarse = torch.load(coarse_path, map_location="cpu", weights_only=False)
            if not np.array_equal(base.labels_from_graph(coarse), record["labels"]):
                raise RuntimeError(f"Metadata/graph label mismatch in {coarse_path}")
            graph = coarse_graph_data(fine, coarse)
        dataset.append(graph)
    return dataset


class GCNWithRWSE(nn.Module):
    def __init__(
        self, hidden_dim: int, layers: int, post_layers: int, dropout: float
    ):
        super().__init__()
        atom_dim = hidden_dim - RWSE_DIM
        self.atom_encoder = nn.Linear(sum(ATOM_FEATURE_DIMS), atom_dim)
        self.rwse_norm = nn.BatchNorm1d(RWSE_STEPS)
        self.rwse_encoder = nn.Linear(RWSE_STEPS, RWSE_DIM)
        self.convs = nn.ModuleList(
            GCNConv(hidden_dim, hidden_dim, add_self_loops=True, normalize=True)
            for _ in range(layers)
        )
        self.norms = nn.ModuleList(nn.BatchNorm1d(hidden_dim) for _ in range(layers))
        head = []
        for _ in range(post_layers - 1):
            head.extend((
                nn.Linear(hidden_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            ))
        head.append(nn.Linear(hidden_dim, len(base.LABEL_COLUMNS)))
        self.head = nn.Sequential(*head)
        self.dropout = dropout

    def forward(self, data: Data) -> torch.Tensor:
        atom = self.atom_encoder(data.x)
        rwse = self.rwse_encoder(self.rwse_norm(data.rwse))
        hidden = torch.cat((atom, rwse), dim=-1)
        for conv, norm in zip(self.convs, self.norms):
            update = conv(hidden, data.edge_index, data.edge_weight)
            update = F.dropout(
                F.gelu(norm(update)), p=self.dropout, training=self.training
            )
            hidden = hidden + update
        weighted_sum = global_add_pool(hidden * data.node_mass, data.batch)
        total_mass = global_add_pool(data.node_mass, data.batch).clamp_min(1.0)
        graph_mean = weighted_sum / total_mass
        return self.head(graph_mean)


def collect_epoch(
    model, loader, device, *, optimizer=None, scaler=None, amp=False
):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_graphs = 0
    all_labels, all_scores = [], []
    for batch in loader:
        batch = batch.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(
                device_type="cuda", dtype=torch.float16, enabled=amp
            ):
                logits = model(batch)
                # GraphGym's multilabel cross_entropy path corresponds to BCE.
                loss = F.binary_cross_entropy_with_logits(logits, batch.y)
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise RuntimeError("Non-finite logits or loss; rerun with --no-amp")
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_norm=1.0, error_if_nonfinite=True
                )
                scaler.step(optimizer)
                scaler.update()
        total_loss += float(loss.item()) * batch.num_graphs
        total_graphs += batch.num_graphs
        all_labels.append(batch.y.detach().cpu())
        all_scores.append(torch.sigmoid(logits.detach().float()).cpu())
    return (
        total_loss / max(total_graphs, 1),
        torch.cat(all_labels).numpy().astype(np.int64),
        torch.cat(all_scores).numpy(),
    )


def calculate_metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    per_label_ap = []
    per_label_auroc = []
    for column in range(labels.shape[1]):
        target = labels[:, column]
        if target.sum() > 0:
            per_label_ap.append(average_precision_score(target, scores[:, column]))
        else:
            per_label_ap.append(float("nan"))
        if np.unique(target).size == 2:
            per_label_auroc.append(roc_auc_score(target, scores[:, column]))
        else:
            per_label_auroc.append(float("nan"))
    predictions = (scores >= 0.5).astype(np.int64)
    return {
        "mean_average_precision": float(np.nanmean(per_label_ap)),
        "mean_auroc": float(np.nanmean(per_label_auroc)),
        "f1_micro_at_0_5": float(
            f1_score(labels, predictions, average="micro", zero_division=0)
        ),
        "f1_macro_at_0_5": float(
            f1_score(labels, predictions, average="macro", zero_division=0)
        ),
        "exact_match_accuracy_at_0_5": float(accuracy_score(labels, predictions)),
        "label_accuracy_at_0_5": float((labels == predictions).mean()),
        "precision_micro_at_0_5": float(
            precision_score(labels, predictions, average="micro", zero_division=0)
        ),
        "recall_micro_at_0_5": float(
            recall_score(labels, predictions, average="micro", zero_division=0)
        ),
        "per_label_average_precision": {
            name: float(value)
            for name, value in zip(base.LABEL_COLUMNS, per_label_ap)
        },
        "per_label_auroc": {
            name: float(value)
            for name, value in zip(base.LABEL_COLUMNS, per_label_auroc)
        },
    }


def result_path(args, mode: str) -> Path:
    name = "gcn_rwse_original" if mode == "original" else f"gcn_rwse_{args.gbcgnn_tag.lower()}"
    return args.out_dir / name / "results.json"


def cosine_warmup_lambda(epoch_index: int, warmup: int, total: int) -> float:
    if warmup > 0 and epoch_index < warmup:
        return float(epoch_index + 1) / float(warmup)
    progress = (epoch_index - warmup) / max(total - warmup - 1, 1)
    progress = min(max(progress, 0.0), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def train_mode(records, mode: str, args, digest: str, audit: dict, wandb_run):
    path = result_path(args, mode)
    if path.exists() and not args.retrain_existing:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("dataset_digest") == digest:
            print(f"Reusing completed result: {path}")
            return saved

    seed_all(args.seed)
    print(f"\n{'=' * 72}\nTRAINING: {mode.upper()} | GCN + RWSE (NO ProtT5)\n{'=' * 72}")
    datasets = {
        fold: build_dataset(records, fold, mode, args) for fold in base.FOLDS
    }
    pin_memory = args.device.startswith("cuda")
    generator = torch.Generator().manual_seed(args.seed)
    loaders = {
        "Fold1": DataLoader(
            datasets["Fold1"], batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=pin_memory, generator=generator,
        ),
        "Fold2": DataLoader(
            datasets["Fold2"], batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=pin_memory,
        ),
        "Test": DataLoader(
            datasets["Test"], batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=pin_memory,
        ),
    }
    model = GCNWithRWSE(
        args.hidden_dim, args.layers, args.post_layers, args.dropout
    ).to(args.device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda epoch: cosine_warmup_lambda(
            epoch, args.warmup_epochs, args.epochs
        ),
    )
    amp_enabled = args.amp and args.device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    run_dir = path.parent
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "best_model.pt"
    best_map = -math.inf
    history = []
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        train_loss, train_y, train_scores = collect_epoch(
            model, loaders["Fold1"], args.device,
            optimizer=optimizer, scaler=scaler, amp=amp_enabled,
        )
        val_loss, val_y, val_scores = collect_epoch(
            model, loaders["Fold2"], args.device,
            scaler=scaler, amp=amp_enabled,
        )
        train_map = calculate_metrics(train_y, train_scores)["mean_average_precision"]
        val_metrics = calculate_metrics(val_y, val_scores)
        val_map = val_metrics["mean_average_precision"]
        lr = optimizer.param_groups[0]["lr"]
        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_mAP": train_map,
            "val_loss": val_loss, "val_mAP": val_map, "lr": lr,
        })
        print(
            f"[{mode}] Epoch {epoch:03d} | loss {train_loss:.4f} | "
            f"train mAP {train_map:.4f} | val mAP {val_map:.4f} | lr {lr:.3e}"
        )
        if wandb_run is not None:
            wandb_run.log({
                f"{mode}/epoch": epoch,
                f"{mode}/train_loss": train_loss,
                f"{mode}/train_mAP": train_map,
                f"{mode}/val_loss": val_loss,
                f"{mode}/val_mAP": val_map,
                f"{mode}/lr": lr,
            })
        if val_map > best_map:
            best_map = val_map
            torch.save({
                "model": model.state_dict(), "epoch": epoch,
                "val_mAP": val_map, "digest": digest,
                "args": {key: str(value) if isinstance(value, Path) else value
                         for key, value in vars(args).items()},
            }, checkpoint_path)
        if epoch % 100 == 0:
            torch.save({
                "model": model.state_dict(), "epoch": epoch,
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "digest": digest,
            }, run_dir / f"checkpoint_epoch_{epoch:03d}.pt")
        scheduler.step()

    checkpoint = torch.load(
        checkpoint_path, map_location=args.device, weights_only=False
    )
    model.load_state_dict(checkpoint["model"])
    test_loss, test_y, test_scores = collect_epoch(
        model, loaders["Test"], args.device,
        scaler=scaler, amp=amp_enabled,
    )
    test_metrics = calculate_metrics(test_y, test_scores)
    result = {
        "model": "Aligned GCN + 20-step RWSE (no ProtT5)",
        "dataset": "LRGB Peptides-func full official splits",
        "mode": mode,
        "gbcgnn_tag": args.gbcgnn_tag if mode == "gbcgnn" else None,
        "split_protocol": (
            "GB-CGNN Fold1 training; original Fold2 validation; original Test"
            if mode == "gbcgnn" else "Fold1/Fold2/Test original"
        ),
        "original_train_fraction": 0.0,
        "coarsening_scope": "Fold1 coarsened; Fold2 and Test remain original",
        "dataset_digest": digest,
        "selection_metric": "validation mean average precision",
        "best_epoch": checkpoint["epoch"],
        "best_val_mAP": checkpoint["val_mAP"],
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "training_minutes": (time.time() - started) / 60.0,
        "dataset_audit": audit,
        "graph_definition": {
            "node": (
                "categorical atom-composition projection (207-D) + "
                "20-step RWSE projection (28-D)"
            ),
            "message_passing": "6 residual GCNConv layers, GELU, BatchNorm",
            "edge": "unit original weights; GB-CGNN contracted coarse weights",
            "bond_attributes": "not consumed by standard GCNConv",
            "readout": "original-node-mass-weighted mean",
            "prot": "not used",
        },
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "history": history,
    }
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[{mode}] TEST mAP {test_metrics['mean_average_precision']:.4f} | "
        f"mean AUROC {test_metrics['mean_auroc']:.4f} | "
        f"F1-micro {test_metrics['f1_micro_at_0_5']:.4f}"
    )
    if wandb_run is not None:
        wandb_run.log({
            f"{mode}/best_epoch": checkpoint["epoch"],
            f"{mode}/best_val_mAP": checkpoint["val_mAP"],
            f"{mode}/test_mAP": test_metrics["mean_average_precision"],
            f"{mode}/test_AUROC": test_metrics["mean_auroc"],
            f"{mode}/test_F1_micro": test_metrics["f1_micro_at_0_5"],
        })
    del model, datasets, loaders
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def save_comparison(results, args) -> Path:
    path = args.out_dir / "comparison_gcn_rwse_gbcgnn.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "mode", "best_epoch", "best_val_mAP", "test_mAP", "test_mean_AUROC",
        "test_f1_micro_at_0_5", "test_f1_macro_at_0_5",
        "test_exact_match_accuracy_at_0_5", "test_label_accuracy_at_0_5",
        "test_precision_micro_at_0_5", "test_recall_micro_at_0_5",
        "training_minutes",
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
                "test_exact_match_accuracy_at_0_5": test["exact_match_accuracy_at_0_5"],
                "test_label_accuracy_at_0_5": test["label_accuracy_at_0_5"],
                "test_precision_micro_at_0_5": test["precision_micro_at_0_5"],
                "test_recall_micro_at_0_5": test["recall_micro_at_0_5"],
                "training_minutes": result["training_minutes"],
            })
    return path


def main() -> None:
    args = parse_args()
    seed_all(args.seed)
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        index = int(args.device.split(":", 1)[1]) if ":" in args.device else 0
        if index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Requested {args.device}, but only {torch.cuda.device_count()} "
                "visible GPU(s). With CUDA_VISIBLE_DEVICES, use --device cuda:0."
            )
        print(f"Using {args.device}: {torch.cuda.get_device_name(index)}")

    records, audit, digest = load_all_graph_records(args.metadata_dir)
    print("Dataset audit:", json.dumps(audit, indent=2))
    file_report = base.verify_files(records, args, exhaustive=args.preflight)
    print("Graph audit:", json.dumps(file_report, indent=2))
    if args.preflight:
        print("PREFLIGHT PASSED: all labels, hashes, files, and splits are aligned.")
        return

    experiment_records = records
    experiment_audit = dict(audit)
    experiment_digest = digest
    if args.smoke_test:
        limits = {"Fold1": 256, "Fold2": 128, "Test": 128}
        experiment_records = {
            fold: records[fold][: limits[fold]] for fold in base.FOLDS
        }
        experiment_audit = {
            **audit,
            "smoke_test_retained": {
                fold: len(experiment_records[fold]) for fold in base.FOLDS
            },
        }
        experiment_digest = hashlib.sha256(
            f"{digest}\nsmoke=256,128,128".encode()
        ).hexdigest()

    wandb_run = None
    if args.wandb:
        try:
            import wandb
        except ImportError as exc:
            raise RuntimeError(
                "wandb is enabled. Install it or pass --no-wandb."
            ) from exc
        wandb_run = wandb.init(
            project=args.wandb_project,
            name=args.run_name,
            config={
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
        )

    try:
        results = [
            train_mode(
                experiment_records, mode, args, experiment_digest,
                experiment_audit, wandb_run,
            )
            for mode in args.modes
        ]
        comparison = save_comparison(results, args)
        print(f"Saved comparison: {comparison}")
    finally:
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
