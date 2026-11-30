#!/usr/bin/env python3
"""Frozen ProtT5-XL + mass-aware GINE on original and UGC LRGB graphs.

This is the LRGB Peptides-func adaptation of ``train_prott5_gine_coarsening.py``.
ProtT5 encodes the amino-acid sequence once and remains frozen.  GINE encodes
the LRGB molecular (atom/bond) graph.  The original and UGC graph variants use
the same sequences, split, model, seed, optimiser, and evaluation protocol.

Peptides-func contains a small number of modified sequences that ProtT5 cannot
represent faithfully.  We use the published valid-sequence index set and then
keep only sequences composed of the 20 standard one-letter amino-acid codes
after upper-casing (D-amino-acid case information is therefore not retained).
The exact retained counts and exclusions are saved with every result.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_add_pool
from tqdm import tqdm


# ======================= CHANGE COMPARISON HERE =======================
DEFAULT_MODES = ("original", "ugc")
DEFAULT_UGC_TAG = "UGC_r0p1_a0p5_p500_s42_norm"
# =====================================================================

AA_ORDER = "ACDEFGHIKLMNPQRSTVWY"
LABEL_COLUMNS = (
    "antifungal",
    "cell_cell_communication",
    "anticancer",
    "drug_delivery_vehicle",
    "antimicrobial",
    "antiviral",
    "antihypertensive",
    "antibacterial",
    "antiparasitic",
    "toxic",
)
FOLDS = ("Fold1", "Fold2", "Test")
SPLIT_TO_FOLD = {"train": "Fold1", "valid": "Fold2", "test": "Test"}
FOLD_TO_RAW = {"Fold1": "train", "Fold2": "val", "Test": "test"}
EXPECTED_FULL_COUNTS = {"Fold1": 10873, "Fold2": 2331, "Test": 2331}
BOND_FEATURE_DIMS = (5, 6, 2)
CACHE_VERSION = "lrgb-prott5-atom-gine-v1"
HF_ROOT = (
    "https://huggingface.co/datasets/scikit-fingerprints/"
    "LRGB_Peptides-func/resolve/main"
)
METADATA_FILES = {
    "peptides_func.csv": f"{HF_ROOT}/peptides_func.csv?download=true",
    "lrgb_splits_peptides_func.json": (
        f"{HF_ROOT}/lrgb_splits_peptides_func.json?download=true"
    ),
    "lrgb_splits_peptides_func_valid_seqs.json": (
        f"{HF_ROOT}/lrgb_splits_peptides_func_valid_seqs.json?download=true"
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data_split"))
    parser.add_argument("--metadata-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--modes", nargs="+", choices=("original", "ugc"), default=DEFAULT_MODES
    )
    parser.add_argument("--ugc-tag", default=DEFAULT_UGC_TAG)
    parser.add_argument("--prot-model", default="Rostlab/prot_t5_xl_uniref50")
    parser.add_argument(
        "--device", default="cuda:0" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--prot-batch-size", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=2e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--resume-best", action="store_true",
                        help="Continue from saved best weights with a fresh optimizer; not an exact resume.")
    parser.add_argument("--rebuild-prot-cache", action="store_true")
    parser.add_argument("--retrain-existing", action="store_true")
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Validate metadata, graph counts, manifests, hashes, and every label; do not train.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Use at most 256/128/128 retained graphs and at most 3 epochs.",
    )
    args = parser.parse_args()
    if len(set(args.modes)) != len(args.modes):
        parser.error("--modes must not contain duplicates")
    if args.metadata_dir is None:
        args.metadata_dir = args.data_dir / "lrgb_sequence_metadata"
    if args.out_dir is None:
        suffix = "_smoke" if args.smoke_test else ""
        args.out_dir = Path(f"runs/lrgb_prott5_gine{suffix}_seed{args.seed}")
    if args.smoke_test:
        args.epochs = min(args.epochs, 3)
        args.patience = min(args.patience, 3)
    return args


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def download_metadata(metadata_dir: Path) -> None:
    metadata_dir.mkdir(parents=True, exist_ok=True)
    for filename, url in METADATA_FILES.items():
        destination = metadata_dir / filename
        if destination.exists():
            continue
        print(f"Downloading {filename} ...")
        temporary = destination.with_suffix(destination.suffix + ".part")
        try:
            urllib.request.urlretrieve(url, temporary)
            temporary.replace(destination)
        except Exception as exc:
            if temporary.exists():
                temporary.unlink()
            raise RuntimeError(
                f"Could not download {filename}. Download it manually from\n{url}\n"
                f"and place it at {destination}. Original error: {exc}"
            ) from exc


def load_records(metadata_dir: Path):
    download_metadata(metadata_dir)
    csv_path = metadata_dir / "peptides_func.csv"
    split_path = metadata_dir / "lrgb_splits_peptides_func.json"
    valid_path = metadata_dir / "lrgb_splits_peptides_func_valid_seqs.json"
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    with split_path.open("r", encoding="utf-8") as handle:
        full_splits = json.load(handle)
    with valid_path.open("r", encoding="utf-8") as handle:
        valid_splits = json.load(handle)

    if len(rows) != 15535:
        raise RuntimeError(f"Expected 15,535 metadata rows, found {len(rows)}")
    missing = [column for column in ("aminoseq", *LABEL_COLUMNS) if column not in rows[0]]
    if missing:
        raise RuntimeError(f"Metadata is missing columns: {missing}")
    expected_keys = {"train", "valid", "test"}
    if set(full_splits) != expected_keys or set(valid_splits) != expected_keys:
        raise RuntimeError("Unexpected LRGB split keys")

    valid_global_ids = {index for values in valid_splits.values() for index in values}
    records = {}
    audit = {
        "full_samples": len(rows),
        "sequence_policy": (
            "published valid-sequence ids; uppercase; only the 20 standard amino acids"
        ),
        "folds": {},
    }
    digest = hashlib.sha256(CACHE_VERSION.encode())
    for split_name, fold in SPLIT_TO_FOLD.items():
        full_ids = full_splits[split_name]
        if len(full_ids) != EXPECTED_FULL_COUNTS[fold]:
            raise RuntimeError(
                f"{fold}: expected {EXPECTED_FULL_COUNTS[fold]} split ids, "
                f"found {len(full_ids)}"
            )
        kept = []
        excluded_modified = 0
        excluded_not_valid = 0
        for local_index, global_index in enumerate(full_ids):
            raw_sequence = rows[global_index]["aminoseq"].strip()
            sequence = raw_sequence.upper()
            if global_index not in valid_global_ids:
                excluded_not_valid += 1
                continue
            if not sequence or any(residue not in AA_ORDER for residue in sequence):
                excluded_modified += 1
                continue
            labels = np.asarray(
                [int(rows[global_index][column]) for column in LABEL_COLUMNS],
                dtype=np.float32,
            )
            kept.append(
                {
                    "local_index": local_index,
                    "global_index": global_index,
                    "sequence": sequence,
                    "labels": labels,
                }
            )
            digest.update(
                f"{fold}\t{local_index}\t{global_index}\t{sequence}\t".encode()
            )
            digest.update(labels.tobytes())
        records[fold] = kept
        audit["folds"][fold] = {
            "full": len(full_ids),
            "retained": len(kept),
            "excluded_by_valid_sequence_list": excluded_not_valid,
            "excluded_remaining_modified_notation": excluded_modified,
        }
    audit["retained_samples"] = sum(len(values) for values in records.values())
    audit["excluded_samples"] = len(rows) - audit["retained_samples"]
    return records, audit, digest.hexdigest()


def graph_path(data_dir: Path, fold: str, local_index: int, mode: str, ugc_tag: str):
    filename = f"{fold}_{local_index:06d}.pt"
    if mode == "original":
        return data_dir / f"graphs_{fold}" / filename
    return data_dir / f"coarsened_{ugc_tag}_{fold}" / filename


def numpy_value(value, dtype=None):
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def labels_from_graph(graph: dict) -> np.ndarray:
    return numpy_value(graph["labels"], np.float32).reshape(-1)


def verify_manifest(data_dir: Path, ugc_tag: str) -> dict:
    path = data_dir / f"coarsened_{ugc_tag}_manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing UGC manifest: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if str(manifest.get("method", "")).upper() != "UGC":
        raise RuntimeError(f"{path} is not a UGC manifest")
    return manifest


def count_pt_files(path: Path) -> int:
    return sum(1 for _ in path.glob("*.pt"))


def verify_files(records, args, *, exhaustive: bool) -> dict:
    report = {"manifest": verify_manifest(args.data_dir, args.ugc_tag), "folds": {}}
    for fold in FOLDS:
        original_dir = args.data_dir / f"graphs_{fold}"
        ugc_dir = args.data_dir / f"coarsened_{args.ugc_tag}_{fold}"
        original_count = count_pt_files(original_dir)
        ugc_count = count_pt_files(ugc_dir)
        expected = EXPECTED_FULL_COUNTS[fold]
        if original_count != expected or ugc_count != expected:
            raise RuntimeError(
                f"{fold}: expected {expected} files in each graph directory; "
                f"found original={original_count}, UGC={ugc_count}"
            )
        check_records = records[fold]
        if not exhaustive and len(check_records) > 3:
            check_records = [check_records[0], check_records[len(check_records) // 2], check_records[-1]]
        iterator = tqdm(check_records, desc=f"Validating {fold}") if exhaustive else check_records
        checked = 0
        for record in iterator:
            expected_labels = record["labels"]
            for mode in ("original", "ugc"):
                path = graph_path(
                    args.data_dir, fold, record["local_index"], mode, args.ugc_tag
                )
                if not path.exists():
                    raise FileNotFoundError(path)
                graph = torch.load(path, map_location="cpu", weights_only=False)
                if not np.array_equal(labels_from_graph(graph), expected_labels):
                    raise RuntimeError(
                        f"Label/order mismatch in {path}; do not train on misaligned sequences"
                    )
                expected_hash = f"{fold}_{record['local_index']:06d}"
                if graph.get("hash") != expected_hash:
                    raise RuntimeError(
                        f"Hash mismatch in {path}: {graph.get('hash')!r} != {expected_hash!r}"
                    )
            checked += 1
        report["folds"][fold] = {
            "original_files": original_count,
            "ugc_files": ugc_count,
            "records_checked": checked,
        }
    return report


@torch.inference_mode()
def build_prott5_cache(records, cache_file: Path, args, digest: str):
    if cache_file.exists() and not args.rebuild_prot_cache:
        saved = torch.load(cache_file, map_location="cpu", weights_only=False)
        if saved.get("digest") == digest and saved.get("model_name") == args.prot_model:
            print(f"Loaded frozen ProtT5 cache: {cache_file}")
            return saved["global_ids"], saved["embeddings"]
    try:
        from transformers import T5EncoderModel, T5Tokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Install requirements-prott5-gine.txt before running this script"
        ) from exc

    ordered = [record for fold in FOLDS for record in records[fold]]
    sequences = [record["sequence"] for record in ordered]
    global_ids = torch.tensor(
        [record["global_index"] for record in ordered], dtype=torch.long
    )
    unique_sequences = list(dict.fromkeys(sequences))
    unique_lookup = {sequence: index for index, sequence in enumerate(unique_sequences)}
    print(
        f"Caching frozen ProtT5 for {len(unique_sequences)} unique standard sequences "
        f"({len(sequences)} samples) ..."
    )
    tokenizer = T5Tokenizer.from_pretrained(args.prot_model, do_lower_case=False)
    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
    encoder = T5EncoderModel.from_pretrained(
        args.prot_model, torch_dtype=dtype, low_cpu_mem_usage=True
    ).to(args.device).eval()
    batches = []
    for start in tqdm(
        range(0, len(unique_sequences), args.prot_batch_size),
        desc="Frozen ProtT5",
    ):
        batch_sequences = unique_sequences[start : start + args.prot_batch_size]
        tokens = tokenizer(
            [" ".join(sequence) for sequence in batch_sequences],
            padding=True,
            truncation=True,
            max_length=1024,
            return_tensors="pt",
        )
        tokens = {key: value.to(args.device) for key, value in tokens.items()}
        hidden = encoder(**tokens).last_hidden_state
        content_mask = tokens["attention_mask"].unsqueeze(-1).bool()
        lengths = tokens["attention_mask"].sum(dim=1)
        for row_index, length in enumerate(lengths.tolist()):
            if length:
                content_mask[row_index, length - 1] = False  # exclude EOS
        pooled = (hidden * content_mask).sum(1) / content_mask.sum(1).clamp_min(1)
        batches.append(pooled.float().cpu())
    unique_embeddings = torch.cat(batches)
    sample_rows = torch.tensor([unique_lookup[sequence] for sequence in sequences])
    embeddings = unique_embeddings[sample_rows]
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "version": CACHE_VERSION,
            "digest": digest,
            "model_name": args.prot_model,
            "global_ids": global_ids,
            "embeddings": embeddings,
        },
        cache_file,
    )
    del encoder, unique_embeddings, batches
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return global_ids, embeddings


def bond_one_hot(edge_attr) -> np.ndarray:
    edge_attr = numpy_value(edge_attr, np.int64)
    if edge_attr.ndim != 2 or edge_attr.shape[1] != len(BOND_FEATURE_DIMS):
        raise RuntimeError(f"Expected bond features [E, 3], got {edge_attr.shape}")
    encoded = []
    for column, cardinality in enumerate(BOND_FEATURE_DIMS):
        values = edge_attr[:, column]
        if values.size and (values.min() < 0 or values.max() >= cardinality):
            raise RuntimeError(
                f"Bond feature {column} outside [0, {cardinality - 1}]"
            )
        encoded.append(np.eye(cardinality, dtype=np.float32)[values])
    return np.concatenate(encoded, axis=1)


def fine_graph_data(graph: dict, prot: torch.Tensor) -> Data:
    edge_index = numpy_value(graph["edge_index"], np.int64)
    if graph.get("edge_attr") is None:
        raise RuntimeError("Original graph has no edge_attr; raw LRGB fallback was not loaded")
    bonds = bond_one_hot(graph["edge_attr"])
    multiplicity = np.ones((bonds.shape[0], 1), dtype=np.float32)
    edge_features = np.concatenate((bonds, multiplicity), axis=1)
    nodes = numpy_value(graph["node_feats"], np.float32)
    return Data(
        x=torch.from_numpy(nodes),
        edge_index=torch.from_numpy(edge_index),
        edge_attr=torch.from_numpy(edge_features),
        node_mass=torch.ones((nodes.shape[0], 1), dtype=torch.float32),
        y=torch.from_numpy(labels_from_graph(graph)).view(1, -1),
        prot=prot.view(1, -1),
    )


def coarse_edge_features(fine: dict, coarse: dict) -> np.ndarray:
    fine_edges = numpy_value(fine["edge_index"], np.int64)
    fine_bonds = bond_one_hot(fine["edge_attr"])
    assignments = numpy_value(coarse["assignments"], np.int64).reshape(-1)
    coarse_edges = numpy_value(coarse["edge_index"], np.int64)
    k = int(coarse["k"])
    if assignments.size != numpy_value(fine["node_feats"]).shape[0]:
        raise RuntimeError("UGC assignment length does not match original node count")

    coarse_keys = coarse_edges[0] * k + coarse_edges[1]
    if np.unique(coarse_keys).size != coarse_keys.size:
        raise RuntimeError("Saved UGC graph contains duplicate coarse edges")
    key_to_row = {int(key): row for row, key in enumerate(coarse_keys.tolist())}
    source_groups = assignments[fine_edges[0]]
    target_groups = assignments[fine_edges[1]]
    # The saved C^T A C graph intentionally retains diagonal edges created by
    # fine bonds whose endpoints land in the same coarse node.
    original_keys = source_groups * k + target_groups
    rows = np.fromiter(
        (key_to_row.get(int(key), -1) for key in original_keys),
        dtype=np.int64,
        count=original_keys.size,
    )
    if np.any(rows < 0):
        raise RuntimeError("Saved UGC edges do not match C^T A C assignments")
    sums = np.zeros((coarse_edges.shape[1], fine_bonds.shape[1]), dtype=np.float32)
    counts = np.zeros(coarse_edges.shape[1], dtype=np.float32)
    np.add.at(sums, rows, fine_bonds)
    np.add.at(counts, rows, 1.0)
    if np.any(counts == 0):
        raise RuntimeError("Saved UGC graph contains an unsupported empty edge")
    saved_weights = numpy_value(coarse["edge_weight"], np.float32).reshape(-1)
    if not np.allclose(counts, saved_weights, atol=1e-4):
        raise RuntimeError("UGC edge weights do not match aggregated edge counts")
    compositions = sums / counts[:, None]
    log_multiplicity = np.log1p(counts[:, None]) / math.log(2.0)
    return np.concatenate((compositions, log_multiplicity), axis=1)


def coarse_graph_data(fine: dict, coarse: dict, prot: torch.Tensor) -> Data:
    nodes = numpy_value(coarse["node_feats"], np.float32)
    assignments = numpy_value(coarse["assignments"], np.int64).reshape(-1)
    mass = np.bincount(assignments, minlength=nodes.shape[0]).astype(np.float32)
    return Data(
        x=torch.from_numpy(nodes),
        edge_index=torch.from_numpy(numpy_value(coarse["edge_index"], np.int64)),
        edge_attr=torch.from_numpy(coarse_edge_features(fine, coarse)),
        node_mass=torch.from_numpy(mass[:, None]),
        y=torch.from_numpy(labels_from_graph(coarse)).view(1, -1),
        prot=prot.view(1, -1),
    )


def load_raw_fold(data_dir: Path, fold: str, raw_cache: dict):
    if fold not in raw_cache:
        path = data_dir / "lrgb_raw" / "peptides-func" / "raw" / f"{FOLD_TO_RAW[fold]}.pt"
        if not path.exists():
            raise FileNotFoundError(
                f"Original graph files lack edge_attr and raw fallback is missing: {path}"
            )
        raw_cache[fold] = torch.load(path, map_location="cpu", weights_only=False)
    return raw_cache[fold]


def ensure_fine_edge_attr(fine: dict, data_dir: Path, fold: str, local_index: int, raw_cache):
    if fine.get("edge_attr") is not None:
        return fine
    raw = load_raw_fold(data_dir, fold, raw_cache)[local_index]
    node_feats, edge_attr, edge_index, labels = raw
    if not np.array_equal(numpy_value(labels, np.float32).reshape(-1), labels_from_graph(fine)):
        raise RuntimeError(f"Raw/saved label mismatch for {fold} index {local_index}")
    fine = dict(fine)
    fine["node_feats"] = numpy_value(node_feats, np.float32)
    fine["edge_attr"] = numpy_value(edge_attr, np.int64)
    fine["edge_index"] = numpy_value(edge_index, np.int64)
    return fine


def build_dataset(records, fold: str, mode: str, args, embedding_lookup) -> list[Data]:
    chosen = records[fold]
    if args.smoke_test:
        limit = {"Fold1": 256, "Fold2": 128, "Test": 128}[fold]
        chosen = chosen[:limit]
    raw_cache = {}
    dataset = []
    for record in tqdm(chosen, desc=f"Loading {mode} {fold}"):
        local_index = record["local_index"]
        fine_path = graph_path(args.data_dir, fold, local_index, "original", args.ugc_tag)
        fine = torch.load(fine_path, map_location="cpu", weights_only=False)
        fine = ensure_fine_edge_attr(fine, args.data_dir, fold, local_index, raw_cache)
        if not np.array_equal(labels_from_graph(fine), record["labels"]):
            raise RuntimeError(f"Metadata/graph label mismatch in {fine_path}")
        prot = embedding_lookup[record["global_index"]]
        if mode == "original":
            data = fine_graph_data(fine, prot)
        else:
            coarse_path = graph_path(args.data_dir, fold, local_index, "ugc", args.ugc_tag)
            coarse = torch.load(coarse_path, map_location="cpu", weights_only=False)
            if not np.array_equal(labels_from_graph(coarse), record["labels"]):
                raise RuntimeError(f"Metadata/graph label mismatch in {coarse_path}")
            data = coarse_graph_data(fine, coarse, prot)
        dataset.append(data)
    return dataset


class ProtT5AtomGINE(nn.Module):
    """Same frozen-ProtT5 + mass-aware GINE pattern as the XUAMP model."""

    def __init__(self, prot_dim: int, hidden: int, layers: int, dropout: float):
        super().__init__()
        self.node_encoder = nn.Sequential(
            nn.Linear(9, hidden), nn.LayerNorm(hidden), nn.ReLU()
        )
        self.edge_encoder = nn.Linear(sum(BOND_FEATURE_DIMS) + 1, hidden)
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
            nn.Linear(hidden, len(LABEL_COLUMNS)),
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


def collect_epoch(model, loader, device, *, optimizer=None, pos_weight=None, scaler=None, amp=False):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    total_graphs = 0
    labels, scores = [], []
    for batch in loader:
        batch = batch.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                logits = model(batch)
                loss = F.binary_cross_entropy_with_logits(
                    logits, batch.y, pos_weight=pos_weight
                )
            if not torch.isfinite(logits).all() or not torch.isfinite(loss):
                raise RuntimeError("Non-finite logits/loss during "
                                   + ("training" if training else "validation/test")
                                   + ". Best checkpoint preserved. Use --no-amp.")
            if training:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0, error_if_nonfinite=True)
                scaler.step(optimizer)
                scaler.update()
        total_loss += float(loss.item()) * batch.num_graphs
        total_graphs += batch.num_graphs
        labels.append(batch.y.detach().cpu())
        scores.append(torch.sigmoid(logits.detach().float()).cpu())
    return (
        total_loss / max(total_graphs, 1),
        torch.cat(labels).numpy().astype(np.int64),
        torch.cat(scores).numpy(),
    )


def metrics(labels: np.ndarray, scores: np.ndarray) -> dict:
    per_label_ap = average_precision_score(labels, scores, average=None)
    per_label_auroc = []
    for column in range(labels.shape[1]):
        if np.unique(labels[:, column]).size == 2:
            per_label_auroc.append(roc_auc_score(labels[:, column], scores[:, column]))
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
        "per_label_average_precision": {
            name: float(value) for name, value in zip(LABEL_COLUMNS, per_label_ap)
        },
        "per_label_auroc": {
            name: float(value) for name, value in zip(LABEL_COLUMNS, per_label_auroc)
        },
    }


def result_path(args, mode: str) -> Path:
    name = "original" if mode == "original" else args.ugc_tag.lower()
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
        "dropout", "lr", "weight_decay", "prot_model", "smoke_test", "ugc_tag"
    )
    if saved.get("dataset_digest") != digest or saved.get("mode") != mode:
        return None
    if any(saved.get("args", {}).get(key) != getattr(args, key) for key in critical):
        return None
    print(f"Reusing completed {mode} result: {path}")
    return saved


def train_mode(records, mode: str, args, embedding_lookup, prot_dim: int, digest: str, audit):
    completed = load_completed(args, mode, digest)
    if completed is not None:
        return completed
    seed_all(args.seed)
    print(f"\n{'=' * 72}\nTRAINING: {mode.upper()} | Frozen ProtT5 + GINE\n{'=' * 72}")
    datasets = {
        fold: build_dataset(records, fold, mode, args, embedding_lookup)
        for fold in FOLDS
    }
    pin_memory = args.device.startswith("cuda")
    generator = torch.Generator().manual_seed(args.seed)
    loaders = {
        "Fold1": DataLoader(
            datasets["Fold1"], batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=pin_memory, generator=generator
        ),
        "Fold2": DataLoader(
            datasets["Fold2"], batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=pin_memory
        ),
        "Test": DataLoader(
            datasets["Test"], batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=pin_memory
        ),
    }
    model = ProtT5AtomGINE(prot_dim, args.hidden_dim, args.layers, args.dropout).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=7, min_lr=1e-6
    )
    amp_enabled = args.amp and args.device.startswith("cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    train_labels = torch.cat([graph.y for graph in datasets["Fold1"]], dim=0)
    positives = train_labels.sum(dim=0)
    negatives = train_labels.size(0) - positives
    pos_weight = (negatives / positives.clamp_min(1)).to(args.device)

    run_dir = result_path(args, mode).parent
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "best_model.pt"
    best_map = -math.inf
    bad_epochs = 0
    history = []
    start_epoch = 1
    recovery = None
    if args.resume_best:
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"No best checkpoint to recover: {checkpoint_path}")
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if saved.get("digest") != digest:
            raise RuntimeError("Checkpoint dataset digest mismatch")
        for key in ("prot_model", "hidden_dim", "layers", "dropout", "ugc_tag", "seed"):
            if saved.get("args", {}).get(key) != getattr(args, key):
                raise RuntimeError(f"Checkpoint configuration mismatch: {key}")
        if any(not torch.isfinite(value).all() for value in saved["model"].values()):
            raise RuntimeError("Best checkpoint itself contains non-finite values")
        model.load_state_dict(saved["model"])
        start_epoch = int(saved["epoch"]) + 1
        best_map = float(saved["val_mAP"])
        recovery = {"from_epoch": saved["epoch"], "optimizer_reset": True,
                    "previous_amp": saved.get("args", {}).get("amp")}
        backup = run_dir / f"best_model_before_recovery_epoch{saved['epoch']}.pt"
        if not backup.exists():
            torch.save(saved, backup)
        print(f"Recovering best epoch {saved['epoch']}; fresh optimizer, AMP={amp_enabled}")
    started = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        train_loss, train_y, train_scores = collect_epoch(
            model, loaders["Fold1"], args.device, optimizer=optimizer,
            pos_weight=pos_weight, scaler=scaler, amp=amp_enabled
        )
        val_loss, val_y, val_scores = collect_epoch(
            model, loaders["Fold2"], args.device, pos_weight=pos_weight,
            scaler=scaler, amp=amp_enabled
        )
        train_map = metrics(train_y, train_scores)["mean_average_precision"]
        val_values = metrics(val_y, val_scores)
        val_map = val_values["mean_average_precision"]
        scheduler.step(val_map)
        history.append({
            "epoch": epoch, "train_loss": train_loss, "train_mAP": train_map,
            "val_loss": val_loss, "val_mAP": val_map,
            "lr": optimizer.param_groups[0]["lr"]
        })
        print(
            f"[{mode}] Epoch {epoch:03d} | loss {train_loss:.4f} | "
            f"train mAP {train_map:.4f} | val mAP {val_map:.4f}"
        )
        if val_map > best_map:
            best_map = val_map
            bad_epochs = 0
            torch.save({
                "model": model.state_dict(), "epoch": epoch,
                "val_mAP": val_map, "digest": digest, "args": vars(args)
            }, checkpoint_path)
        else:
            bad_epochs += 1
            if bad_epochs >= args.patience:
                print(f"[{mode}] Early stopping.")
                break

    checkpoint = torch.load(checkpoint_path, map_location=args.device, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    test_loss, test_y, test_scores = collect_epoch(
        model, loaders["Test"], args.device, pos_weight=pos_weight,
        scaler=scaler, amp=amp_enabled
    )
    test_metrics = metrics(test_y, test_scores)
    result = {
        "model": "Frozen ProtT5-XL + mass-aware atom/bond GINE",
        "dataset": "LRGB Peptides-func standard-residue subset",
        "mode": mode,
        "ugc_tag": args.ugc_tag if mode == "ugc" else None,
        "dataset_digest": digest,
        "selection_metric": "validation mean average precision",
        "best_epoch": checkpoint["epoch"],
        "best_val_mAP": checkpoint["val_mAP"],
        "test_loss": test_loss,
        "test_metrics": test_metrics,
        "training_minutes": (time.time() - started) / 60.0,
        "dataset_audit": audit,
        "graph_definition": {
            "node": "9 LRGB atom features; UGC nodes use saved pooled features",
            "edge": "13-D bond-category composition plus log2(1 + multiplicity)",
            "readout": "original-node-mass-weighted mean and sum",
            "prot": "frozen ProtT5 mean embedding excluding EOS",
        },
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "history": history,
        "recovery": recovery,
    }
    result_path(args, mode).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"[{mode}] TEST mAP {test_metrics['mean_average_precision']:.4f} | "
        f"mean AUROC {test_metrics['mean_auroc']:.4f} | "
        f"F1-micro {test_metrics['f1_micro_at_0_5']:.4f}"
    )
    del model, datasets, loaders
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def save_comparison(results, args) -> Path:
    path = args.out_dir / "comparison.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = (
        "mode", "best_epoch", "best_val_mAP", "test_mAP", "test_mean_AUROC",
        "test_f1_micro_at_0_5", "test_f1_macro_at_0_5", "training_minutes"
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
                "training_minutes": result["training_minutes"],
            })
    return path


def main() -> None:
    args = parse_args()
    seed_all(args.seed)
    if args.device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        index = int(args.device.split(":", 1)[1]) if ":" in args.device else 0
        if index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Requested {args.device}, but only {torch.cuda.device_count()} visible GPU(s). "
                "With CUDA_VISIBLE_DEVICES set to one physical GPU, use --device cuda:0."
            )
        print(f"Using {args.device}: {torch.cuda.get_device_name(index)}")

    records, audit, digest = load_records(args.metadata_dir)
    print("Sequence audit:", json.dumps(audit, indent=2))
    file_report = verify_files(records, args, exhaustive=args.preflight)
    print("Graph audit:", json.dumps(file_report, indent=2))
    if args.preflight:
        print("PREFLIGHT PASSED: sequence-to-graph labels and ordering are aligned.")
        return

    experiment_records = records
    experiment_digest = digest
    experiment_audit = dict(audit)
    if args.smoke_test:
        limits = {"Fold1": 256, "Fold2": 128, "Test": 128}
        experiment_records = {
            fold: records[fold][: limits[fold]] for fold in FOLDS
        }
        experiment_digest = hashlib.sha256(
            f"{digest}\nsmoke=256,128,128".encode()
        ).hexdigest()
        experiment_audit = {
            **audit,
            "smoke_test_retained": {
                fold: len(experiment_records[fold]) for fold in FOLDS
            },
        }

    cache_file = args.out_dir / "cache" / f"{args.prot_model.replace('/', '_')}.pt"
    global_ids, embeddings = build_prott5_cache(
        experiment_records, cache_file, args, experiment_digest
    )
    embedding_lookup = {
        int(global_index): embeddings[row]
        for row, global_index in enumerate(global_ids.tolist())
    }
    results = [
        train_mode(
            experiment_records,
            mode,
            args,
            embedding_lookup,
            embeddings.size(1),
            experiment_digest,
            experiment_audit,
        )
        for mode in args.modes
    ]
    comparison = save_comparison(results, args)
    print(f"Saved comparison: {comparison}")


if __name__ == "__main__":
    main()
