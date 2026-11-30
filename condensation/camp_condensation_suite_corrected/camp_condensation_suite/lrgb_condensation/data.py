import numpy as np
import torch
from torch_geometric.data import Data

def _as_data(obj) -> Data:
    if isinstance(obj, Data):
        return obj

    if isinstance(obj, dict):
        aliases = {
            "node_feat": "x",
            "node_feats": "x",
            "node_features": "x",
            "edges": "edge_index",
            "edge_feat": "edge_attr",
            "label": "y",
            "labels": "y",
        }

        payload = {}

        for key, value in obj.items():
            key = aliases.get(key, key)

            # Convert NumPy arrays to PyTorch tensors.
            if isinstance(value, np.ndarray):
                value = torch.from_numpy(value)

            # Keep tensors used by PyG Data.
            if isinstance(value, torch.Tensor):
                payload[key] = value

        data = Data(**payload)

        for key in ("hash", "global_index", "local_index"):
            if key in obj:
                setattr(data, key, obj[key])

        return data

    raise TypeError(f"Unsupported graph object: {type(obj)!r}")


def clone_graph(graph: Data) -> Data:
    out = Data()
    for key, value in graph.to_dict().items():
        setattr(out, key, value.clone() if isinstance(value, torch.Tensor) else value)
    for key in ("local_index", "global_index", "source_path"):
        if hasattr(graph, key):
            setattr(out, key, getattr(graph, key))
    return out


