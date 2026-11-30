from __future__ import annotations

import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.parameter import UninitializedParameter
import torch.nn.functional as F
from torch_geometric.data import Batch, Data
from torch_geometric.utils import degree, dropout_edge
from tqdm import trange

from .data import clone_graph
from .models import GraphPredictor


def label_signature(y: torch.Tensor) -> str:
    return "".join("1" if float(v) >= 0.5 else "0" for v in y.view(-1))


def node_budget(graphs: list[Data], ratio: float) -> int:
    if not 0 < ratio < 1:
        raise ValueError("ratio must be strictly between 0 and 1")
    return max(1, round(sum(g.num_nodes for g in graphs) * ratio))


def balanced_initialization(graphs: list[Data], budget: int, seed: int) -> list[Data]:
    rng = random.Random(seed)
    groups = defaultdict(list)
    for graph in graphs:
        groups[label_signature(graph.y)].append(graph)
    for values in groups.values():
        rng.shuffle(values)
    ordered = []
    while groups:
        for key in sorted(list(groups)):
            if groups[key]:
                ordered.append(groups[key].pop())
            if not groups[key]:
                del groups[key]
    chosen, total = [], 0
    for graph in ordered:
        if total + graph.num_nodes > budget:
            continue
        chosen.append(clone_graph(graph))
        total += graph.num_nodes
        if total >= budget:
            break
    if not chosen and graphs and budget >= min(g.num_nodes for g in graphs):
        chosen = [clone_graph(min(graphs, key=lambda g: g.num_nodes))]
    return chosen


def prepare_learnable(graphs: list[Data], hidden: int, device: torch.device,
                      learn_labels: bool = True,
                      learn_prot: bool = True) -> tuple[list[Data], nn.ParameterList]:
    params = nn.ParameterList()
    for graph in graphs:
        graph.x_cont = nn.Parameter(torch.zeros((graph.num_nodes, hidden), device=device))
        params.append(graph.x_cont)
        if learn_labels:
            eps = 1e-4
            initial = graph.y.clamp(eps, 1 - eps)
            graph.y_logits = nn.Parameter(torch.logit(initial).to(device))
            params.append(graph.y_logits)
        if learn_prot and hasattr(graph, "prot_emb"):
            graph.prot_parameter = nn.Parameter(graph.prot_emb.view(-1).clone().to(device))
            params.append(graph.prot_parameter)
    return graphs, params


def materialize(graphs: list[Data]) -> list[Data]:
    output = []
    for source in graphs:
        graph = clone_graph(source)
        if hasattr(source, "x_cont"):
            graph.x_cont = source.x_cont.detach().cpu()
        if hasattr(source, "edge_attr_cont"):
            graph.edge_attr_cont = source.edge_attr_cont.detach().cpu()
        if hasattr(source, "y_logits"):
            graph.y = torch.sigmoid(source.y_logits.detach().cpu())
        if hasattr(source, "prot_parameter"):
            graph.prot_emb = source.prot_parameter.detach().cpu().view(1, -1)
        for key in ("y_logits", "prot_parameter"):
            if key in graph: del graph[key]
        output.append(graph)
    return output


def make_batch(graphs: list[Data], device: torch.device) -> Batch:
    ready = []
    for source in graphs:
        graph = source.clone()
        if hasattr(source, "y_logits"):
            graph.y = torch.sigmoid(source.y_logits)
        if hasattr(source, "prot_parameter"):
            graph.prot_emb = source.prot_parameter.view(1, -1)
        ready.append(graph)
    return Batch.from_data_list(ready).to(device)


def bce(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, targets.view(logits.shape))


def doscond(real: list[Data], budget: int, args, device: torch.device):
    synthetic = balanced_initialization(real, budget, args.seed)
    synthetic, parameters = prepare_learnable(synthetic, args.hidden, device, True, False)
    surrogate = GraphPredictor("gcn", args.hidden, 2, 0.0).to(device)
    optimizer = torch.optim.Adam(parameters, lr=args.condense_lr)
    rng = random.Random(args.seed)
    history = []
    batch_size = min(args.condense_batch_size, len(synthetic), len(real))
    for step in trange(args.condense_steps, desc="DosCond"):
        surrogate.apply(lambda m: m.reset_parameters() if hasattr(m, "reset_parameters") else None)
        real_graphs = rng.sample(real, batch_size)
        synth_graphs = rng.sample(synthetic, batch_size)
        rb = make_batch(real_graphs, device)
        sb = make_batch(synth_graphs, device)
        real_loss = bce(surrogate(rb), rb.y)
        active_parameters = [
            parameter
            for parameter in surrogate.parameters()
            if parameter.requires_grad
            and not isinstance(parameter, UninitializedParameter)
        ]
        real_grad = torch.autograd.grad(
            real_loss, active_parameters, allow_unused=True
        )
        synth_loss = bce(surrogate(sb), sb.y)
        synth_grad = torch.autograd.grad(
            synth_loss, active_parameters, create_graph=True, allow_unused=True
        )
        terms = []
        for rg, sg in zip(real_grad, synth_grad):
            if rg is not None and sg is not None:
                terms.append(1 - F.cosine_similarity(rg.detach().flatten(), sg.flatten(), dim=0))
        match = torch.stack(terms).mean()
        optimizer.zero_grad(set_to_none=True)
        match.backward()
        optimizer.step()
        if step % max(1, args.log_every) == 0:
            history.append({"step": step, "gradient_match_loss": float(match.detach())})
    return materialize(synthetic), history


@torch.no_grad()
def graph_embeddings(model, graphs: list[Data], device, batch_size: int = 8):
    outputs = []
    model.eval()
    for start in range(0, len(graphs), batch_size):
        batch = make_batch(graphs[start:start + batch_size], device)
        outputs.append(model(batch, return_embedding=True).cpu())
    return torch.cat(outputs)


def _kernel(a: torch.Tensor, b: torch.Tensor, sigma: float) -> torch.Tensor:
    distances = torch.cdist(a, b).square()
    return torch.exp(-distances / (2 * sigma * sigma))


def kidd(real: list[Data], budget: int, args, device: torch.device):
    synthetic = balanced_initialization(real, budget, args.seed)
    synthetic, parameters = prepare_learnable(synthetic, args.hidden, device, True, False)
    encoder = GraphPredictor("gine", args.hidden, 3, 0.0).to(device).eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    rng = random.Random(args.seed)
    optimizer = torch.optim.Adam(parameters, lr=args.condense_lr)
    history = []
    subset_size = min(args.kernel_real_samples, len(real))
    target_graphs = rng.sample(real, subset_size)
    target_y = torch.stack([g.y for g in target_graphs]).view(-1,1).to(device)
    with torch.no_grad():
        target_z = graph_embeddings(encoder, target_graphs, device).to(device)
    for step in trange(args.condense_steps, desc="KiDD"):
        synth_subset = rng.sample(synthetic, min(args.kernel_synthetic_samples, len(synthetic)))
        sb = make_batch(synth_subset, device)
        synth_z = encoder(sb, return_embedding=True)
        synth_y = sb.y.view(len(synth_subset), 1)
        k_ss = _kernel(synth_z, synth_z, args.kernel_sigma)
        eye = torch.eye(k_ss.size(0), device=device)
        alpha = torch.linalg.solve(k_ss + args.kernel_ridge * eye, synth_y)
        prediction = _kernel(target_z, synth_z, args.kernel_sigma) @ alpha
        loss = F.binary_cross_entropy(prediction.clamp(1e-5, 1 - 1e-5), target_y)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % max(1, args.log_every) == 0:
            history.append({"step": step, "krr_bce": float(loss.detach())})
    return materialize(synthetic), history


def wl_signature(graph: Data, height: int = 3) -> str:
    x = graph.x.detach().cpu()
    labels = [hashlib.sha1(row.numpy().tobytes()).hexdigest()[:10] for row in x]
    src, dst = graph.edge_index.detach().cpu().tolist()
    neighbors = [[] for _ in range(graph.num_nodes)]
    for u, v in zip(src, dst):
        neighbors[u].append(v)
    bag = Counter(labels)
    for _ in range(height):
        updated = []
        for node, label in enumerate(labels):
            text = label + "|" + "|".join(sorted(labels[v] for v in neighbors[node]))
            updated.append(hashlib.sha1(text.encode()).hexdigest()[:10])
        labels = updated
        bag.update(labels)
    return hashlib.sha1(json.dumps(sorted(bag.items())).encode()).hexdigest()


def mirage(real: list[Data], budget: int, args, device: torch.device):
    del device
    buckets = defaultdict(list)
    for graph in real:
        buckets[(label_signature(graph.y), wl_signature(graph, args.mirage_height))].append(graph)
    ranked = sorted(buckets.values(), key=lambda values: (-len(values), values[0].num_nodes))
    selected, total = [], 0
    cursor = 0
    while total < budget and ranked:
        values = ranked[cursor % len(ranked)]
        graph = min(values, key=lambda g: abs(g.num_nodes - np.median([v.num_nodes for v in values])))
        if total + graph.num_nodes <= budget:
            chosen = clone_graph(graph)
            # Whole-graph WL representative; no tree mining or frequency-weighted loss.
            selected.append(chosen)
            total += graph.num_nodes
        ranked.remove(values)
        cursor += 1
    if total < budget:
        remaining = [g for g in real if all(getattr(s, "source_path", None) != getattr(g, "source_path", None) for s in selected)]
        for graph in sorted(remaining, key=lambda g: g.num_nodes):
            if total + graph.num_nodes > budget:
                continue
            selected.append(clone_graph(graph)); total += graph.num_nodes
            if total >= budget:
                break
    history = [{"wl_buckets": len(buckets), "selected_graphs": len(selected), "selected_nodes": total}]
    return selected, history


def _augment(graph: Data) -> Data:
    out = graph.clone()
    out.edge_index, mask = dropout_edge(out.edge_index, p=0.2, training=True)
    if out.edge_attr is not None and mask.numel() == graph.edge_attr.size(0):
        out.edge_attr = out.edge_attr[mask]
    return out


def sgdc(real: list[Data], budget: int, args, device: torch.device):
    encoder = GraphPredictor("gine", args.hidden, 3, 0.0).to(device)
    optimizer = torch.optim.Adam(encoder.parameters(), lr=args.ssl_lr)
    rng = random.Random(args.seed)
    ssl_history = []
    for step in trange(args.ssl_steps, desc="SGDC GraphCL pretrain"):
        items = rng.sample(real, min(args.condense_batch_size, len(real)))
        a = make_batch([_augment(g) for g in items], device)
        b = make_batch([_augment(g) for g in items], device)
        za = F.normalize(encoder(a, return_embedding=True), dim=-1)
        zb = F.normalize(encoder(b, return_embedding=True), dim=-1)
        logits = za @ zb.T / args.ssl_temperature
        labels = torch.arange(logits.size(0), device=device)
        loss = (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2
        optimizer.zero_grad(set_to_none=True); loss.backward(); optimizer.step()
        if step % max(1, args.log_every) == 0:
            ssl_history.append({"step": step, "graphcl_loss": float(loss.detach())})
    embeddings = graph_embeddings(encoder, real, device)
    chosen_indices, visited, total = [], set(), 0
    center = embeddings.mean(0, keepdim=True)
    first = int(torch.cdist(embeddings, center).argmin())
    candidates = {first}
    min_dist = torch.cdist(embeddings, embeddings[first:first + 1]).view(-1)
    max_farthest = min(args.sgdc_farthest_centers, len(real))
    while total < budget and len(visited) < max_farthest:
        available = candidates - visited
        idx = max(available, key=lambda i: float(min_dist[i])) if available else int(min_dist.argmax())
        visited.add(idx)
        if total + real[idx].num_nodes <= budget:
            chosen_indices.append(idx); total += real[idx].num_nodes
        min_dist = torch.minimum(min_dist, torch.cdist(embeddings, embeddings[idx:idx + 1]).view(-1))
        ranked = torch.argsort(min_dist, descending=True).tolist()
        next_index = next((i for i in ranked if i not in visited), None)
        if next_index is not None:
            candidates.add(int(next_index))
    # A 0.5 node budget is far larger than usual condensation budgets.  Finish
    # it with diverse, label-balanced real initializers rather than an O(N^2)
    # farthest-point loop.
    if total < budget:
        remaining = [real[i] for i in torch.argsort(min_dist, descending=True).tolist() if i not in visited]
        extra = balanced_initialization(remaining, budget - total, args.seed + 1)
        selected = [clone_graph(real[i]) for i in chosen_indices] + extra
        total = sum(g.num_nodes for g in selected)
    else:
        selected = [clone_graph(real[i]) for i in chosen_indices]
    history = ssl_history + [{"selected_graphs": len(selected), "selected_nodes": total}]
    return selected, history


METHODS = {"doscond": doscond, "kidd": kidd, "mirage": mirage, "sgdc": sgdc}


def run_condensation(method: str, graphs: list[Data], ratio: float, args, device):
    if method not in METHODS:
        raise ValueError(f"Unknown method {method}; choose {sorted(METHODS)}")
    budget = node_budget(graphs, ratio)
    condensed, history = METHODS[method](graphs, budget, args, device)
    if not condensed:
        raise ValueError("Node budget cannot fit any graph; increase ratio")
    if {label_signature(g.y) for g in condensed} != {"0","1"}:
        raise ValueError("Reduction lost a binary class; increase budget or change initialization")
    achieved_nodes = sum(g.num_nodes for g in condensed)
    stats = {
        "method": method, "requested_node_ratio": ratio, "target_nodes": budget,
        "original_graphs": len(graphs), "original_nodes": sum(g.num_nodes for g in graphs),
        "condensed_graphs": len(condensed), "condensed_nodes": achieved_nodes,
        "achieved_node_ratio": achieved_nodes / sum(g.num_nodes for g in graphs),
    }
    return condensed, history, stats
