import csv, hashlib, json, urllib.request
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GINEConv, GCNConv, global_add_pool
from torch_geometric.transforms import AddRandomWalkPE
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
