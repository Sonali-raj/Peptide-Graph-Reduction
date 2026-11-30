from __future__ import annotations

import torch
from torch import nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv, GCNConv, GINEConv, global_mean_pool

try:
    from ogb.graphproppred.mol_encoder import AtomEncoder, BondEncoder
except Exception:  # pragma: no cover
    AtomEncoder = BondEncoder = None


class FlexibleNodeEncoder(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.hidden = hidden
        self.atom = AtomEncoder(hidden) if AtomEncoder else None
        self.fallback = nn.ModuleList([nn.Embedding(128, hidden) for _ in range(9)])
        # Peptides-func has exactly nine atom fields. A fixed projection keeps
        # all parameters initialized even when the categorical encoder is used.
        self.cont = nn.Linear(9, hidden)

    def forward(self, data):
        residual = None
        if hasattr(data, "x_cont") and data.x_cont is not None:
            residual = data.x_cont.float()
            residual = residual if residual.size(-1) == self.hidden else self.cont(residual)
        if data.x.is_floating_point():
            base = self.cont(data.x.float())
            return base if residual is None else base + residual
        if self.atom is not None:
            base = self.atom(data.x.long())
        else:
            base = sum(emb(data.x[:, i].clamp(0, 127)) for i, emb in enumerate(self.fallback[:data.x.size(1)]))
        return base if residual is None else base + residual


class FlexibleEdgeEncoder(nn.Module):
    def __init__(self, hidden: int):
        super().__init__()
        self.hidden = hidden
        self.bond = BondEncoder(hidden) if BondEncoder else None
        self.fallback = nn.ModuleList([nn.Embedding(32, hidden) for _ in range(3)])
        # Peptides-func has exactly three bond fields.
        self.cont = nn.Linear(3, hidden)

    def forward(self, data):
        residual = None
        if hasattr(data, "edge_attr_cont") and data.edge_attr_cont is not None:
            residual = data.edge_attr_cont.float()
            residual = residual if residual.size(-1) == self.hidden else self.cont(residual)
        if data.edge_attr is None:
            base = torch.zeros((data.edge_index.size(1), self.hidden), device=data.edge_index.device)
            return base if residual is None else base + residual
        if data.edge_attr.is_floating_point():
            base = self.cont(data.edge_attr.float())
            return base if residual is None else base + residual
        if self.bond is not None:
            base = self.bond(data.edge_attr.long())
        else:
            base = sum(emb(data.edge_attr[:, i].clamp(0, 31)) for i, emb in enumerate(self.fallback[:data.edge_attr.size(1)]))
        return base if residual is None else base + residual


class GraphPredictor(nn.Module):
    def __init__(self, architecture: str, hidden: int = 128, layers: int = 6,
                 dropout: float = 0.2, use_prott5: bool = False):
        super().__init__()
        self.architecture = architecture.lower()
        self.use_prott5 = use_prott5
        self.dropout = dropout
        self.node_encoder = FlexibleNodeEncoder(hidden)
        self.edge_encoder = FlexibleEdgeEncoder(hidden)
        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(layers):
            if self.architecture == "gcn":
                conv = GCNConv(hidden, hidden)
            elif self.architecture == "gat":
                conv = GATv2Conv(hidden, hidden // 4, heads=4, edge_dim=hidden)
            elif self.architecture == "gine":
                mlp = nn.Sequential(nn.Linear(hidden, 2 * hidden), nn.ReLU(), nn.Linear(2 * hidden, hidden))
                conv = GINEConv(mlp, edge_dim=hidden)
            else:
                raise ValueError(f"Unknown architecture: {architecture}")
            self.convs.append(conv)
            self.norms.append(nn.BatchNorm1d(hidden))
        if use_prott5:
            self.prot = nn.Sequential(nn.LayerNorm(1024), nn.Linear(1024, hidden), nn.ReLU(), nn.Dropout(dropout))
            self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 10))
        else:
            self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, 10))

    def forward(self, data, return_embedding: bool = False):
        x = self.node_encoder(data)
        edge_emb = self.edge_encoder(data)
        for conv, norm in zip(self.convs, self.norms):
            residual = x
            if self.architecture == "gcn":
                x = conv(x, data.edge_index)
            elif self.architecture == "gat":
                x = conv(x, data.edge_index, edge_emb)
            else:
                x = conv(x, data.edge_index, edge_emb)
            x = F.dropout(F.relu(norm(x)) + residual, p=self.dropout, training=self.training)
        graph_emb = global_mean_pool(x, data.batch)
        if self.use_prott5:
            if not hasattr(data, "prot_emb"):
                raise RuntimeError("ProtT5+GINE requires prot_emb for every graph")
            prot = data.prot_emb.view(graph_emb.size(0), -1).float()
            graph_emb = torch.cat([graph_emb, self.prot(prot)], dim=-1)
        return graph_emb if return_embedding else self.head(graph_emb)


def build_model(name: str, hidden: int, layers: int, dropout: float) -> GraphPredictor:
    key = name.lower().replace("+", "_").replace("-", "_")
    if key in {"prott5_gine", "frozen_prott5_gine"}:
        return GraphPredictor("gine", hidden, layers, dropout, use_prott5=True)
    return GraphPredictor(key, hidden, layers, dropout, use_prott5=False)
