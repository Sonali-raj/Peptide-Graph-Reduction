import argparse
import tempfile
from pathlib import Path

import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from lrgb_condensation.condense import run_condensation
from lrgb_condensation.models import build_model


def graph(index):
    nodes = 8 + index % 4
    src = torch.arange(nodes)
    dst = (src + 1) % nodes
    edge_index = torch.stack([torch.cat([src, dst]), torch.cat([dst, src])])
    data = Data(
        x=torch.randint(0, 2, (nodes, 9)),
        edge_index=edge_index,
        edge_attr=torch.randint(0, 2, (edge_index.size(1), 3)),
        y=torch.randint(0, 2, (10,)).float(),
        prot_emb=torch.randn(1, 1024),
    )
    data.global_index = index
    return data


def args():
    return argparse.Namespace(seed=42, hidden=32, condense_lr=1e-2,
        condense_batch_size=4, condense_steps=1, log_every=1,
        kernel_real_samples=8, kernel_synthetic_samples=8,
        kernel_sigma=2.0, kernel_ridge=1e-3,
        mirage_height=2, ssl_lr=1e-3, ssl_steps=1, ssl_temperature=0.2,
        sgdc_farthest_centers=8)


def test_all_methods_and_models():
    original = [graph(i) for i in range(16)]
    for method in ("doscond", "kidd", "mirage", "sgdc"):
        condensed, _, stats = run_condensation(method, original, 0.5, args(), torch.device("cpu"))
        assert condensed and 0 < stats["achieved_node_ratio"] <= 0.55
        batch = next(iter(DataLoader(condensed[:4], batch_size=4)))
        for model in ("GCN", "GAT", "GINE", "ProtT5_GINE"):
            output = build_model(model, 32, 2, 0.1)(batch)
            assert output.shape == (min(4, len(condensed)), 10)
