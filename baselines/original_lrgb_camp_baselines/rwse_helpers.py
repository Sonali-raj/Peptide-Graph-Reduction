import csv, hashlib, json, urllib.request
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GINEConv, GCNConv, global_add_pool
from torch_geometric.transforms import AddRandomWalkPE
import lrgb_helpers as base
from ogb.utils.features import get_atom_feature_dims
ATOM_FEATURE_DIMS = tuple(get_atom_feature_dims())
RWSE_STEPS=20
RWSE_DIM=28
RWSE_TRANSFORM=AddRandomWalkPE(walk_length=RWSE_STEPS,attr_name='rwse')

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
        raise RuntimeError("GW assignment length does not match fine node count")
    if assignments.size and (
        assignments.min() < 0 or assignments.max() >= coarse_nodes
    ):
        raise RuntimeError("GW assignments contain an invalid supernode index")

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

def normalized_edge_weights(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Return D^-1/2 A D^-1/2 weights for an original molecular graph."""
    edges = edge_index.detach().cpu().numpy()
    adjacency = np.zeros((num_nodes, num_nodes), dtype=np.float64)
    if edges.shape[1]:
        adjacency[edges[0], edges[1]] = 1.0
        adjacency = np.maximum(adjacency, adjacency.T)
    np.fill_diagonal(adjacency, 0.0)
    degree = adjacency.sum(axis=1)
    inv_sqrt = np.zeros_like(degree)
    positive = degree > 0
    inv_sqrt[positive] = 1.0 / np.sqrt(degree[positive])
    weights = inv_sqrt[edges[0]] * inv_sqrt[edges[1]]
    return torch.from_numpy(weights.astype(np.float32, copy=False))

class GCNWithRWSE(nn.Module):
    def __init__(
        self, hidden_dim: int, layers: int, post_layers: int, dropout: float, outputs: int=10
    ):
        super().__init__()
        atom_dim = hidden_dim - RWSE_DIM
        self.atom_encoder = nn.Linear(sum(ATOM_FEATURE_DIMS), atom_dim)
        self.rwse_norm = nn.BatchNorm1d(RWSE_STEPS)
        self.rwse_encoder = nn.Linear(RWSE_STEPS, RWSE_DIM)
        self.convs = nn.ModuleList(
            # GW-KGC already stores the official propagation weights. Original
            # validation/test graphs receive matching normalized weights above.
            GCNConv(hidden_dim, hidden_dim, add_self_loops=False, normalize=False)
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
        head.append(nn.Linear(hidden_dim, outputs))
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
