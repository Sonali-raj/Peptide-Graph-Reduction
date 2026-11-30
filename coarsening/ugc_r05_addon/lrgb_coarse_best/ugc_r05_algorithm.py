"""Universal Graph Coarsening (UGC) for small attributed graphs.

This module adapts Algorithm 1 and Algorithm 3 from:

    Kataria et al., "Fast and Scalable Hashing-Based Universal Graph
    Coarsening," IEEE TPAMI, 2026.

The implementation is deliberately independent of PyTorch/PyG so that the
coarsening logic can be tested in isolation.  It uses the paper's augmented
feature projection

    F = [(1 - alpha) X, alpha A]

without materialising the dense adjacency block.  Instead, A @ W is computed
directly from ``edge_index``.  Nodes are assigned to the modal LSH bucket
across the random projectors, and the bin width is searched to approach a
requested number of supernodes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass(frozen=True)
class UGCResult:
    """Output of :func:`coarsen_graph_ugc`."""

    assignments: np.ndarray
    coarse_features: np.ndarray
    coarse_edge_index: np.ndarray
    coarse_edge_weight: np.ndarray
    bin_width: float
    target_nodes: int
    actual_nodes: int
    alpha: float
    num_projectors: int

    @property
    def retain_ratio(self) -> float:
        return self.actual_nodes / self.assignments.size


def _validate_inputs(
    node_features: np.ndarray,
    edge_index: np.ndarray,
    edge_weight: Optional[np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.asarray(node_features, dtype=np.float32)
    edges = np.asarray(edge_index, dtype=np.int64)

    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError("node_features must have shape [num_nodes, num_features]")
    if edges.ndim != 2 or edges.shape[0] != 2:
        raise ValueError("edge_index must have shape [2, num_edges]")
    if edges.size and (edges.min() < 0 or edges.max() >= x.shape[0]):
        raise ValueError("edge_index contains a node outside node_features")

    if edge_weight is None:
        weights = np.ones(edges.shape[1], dtype=np.float32)
    else:
        weights = np.asarray(edge_weight, dtype=np.float32).reshape(-1)
        if weights.size != edges.shape[1]:
            raise ValueError("edge_weight must contain one value per edge")

    return x, edges, weights


def _scale_hash_features(x: np.ndarray) -> np.ndarray:
    """Column-scale categorical/numeric features for the hashing objective.

    Peptides-func uses categorical atom features whose columns have different
    numeric ranges.  Scaling only affects the UGC assignment calculation; the
    original features are retained when supernode features are averaged.
    """

    scale = np.max(np.abs(x), axis=0)
    scale[scale < 1e-12] = 1.0
    return x / scale


def augmented_random_projection(
    node_features: np.ndarray,
    edge_index: np.ndarray,
    edge_weight: Optional[np.ndarray] = None,
    *,
    alpha: float = 0.5,
    num_projectors: int = 500,
    seed: int = 42,
    normalize_features: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Project the UGC augmented features without building dense ``[X, A]``.

    Returns ``(projected_features, unit_bias)``.  ``unit_bias`` is sampled once
    and reused during bin-width search, making the search deterministic and
    substantially less noisy than resampling a new hash family at every step.
    """

    x, edges, weights = _validate_inputs(node_features, edge_index, edge_weight)
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    if num_projectors < 1:
        raise ValueError("num_projectors must be positive")

    hash_x = _scale_hash_features(x) if normalize_features else x
    rng = np.random.default_rng(seed)

    # A 2-stable LSH family uses Gaussian projectors.  Splitting the projector
    # into feature and adjacency blocks is algebraically identical to F @ W.
    w_x = rng.standard_normal(
        (hash_x.shape[1], num_projectors), dtype=np.float32
    )
    w_a = rng.standard_normal((x.shape[0], num_projectors), dtype=np.float32)

    projected = (1.0 - alpha) * (hash_x @ w_x)
    if edges.shape[1]:
        structural = np.zeros_like(projected)
        src, dst = edges
        contributions = w_a[dst] * weights[:, None]
        np.add.at(structural, src, contributions)
        projected += alpha * structural

    # The official implementation samples a uniform offset per projector.
    # Storing it in unit-bin coordinates lets a single hash family be reused
    # for every candidate bin width.
    unit_bias = rng.uniform(-1.0, 1.0, size=num_projectors).astype(np.float32)
    return projected.astype(np.float32, copy=False), unit_bias


def _row_modes(values: np.ndarray) -> np.ndarray:
    modes = np.empty(values.shape[0], dtype=np.int64)
    for row_index, row in enumerate(values):
        unique, counts = np.unique(row, return_counts=True)
        modes[row_index] = unique[np.argmax(counts)]
    return modes


def hash_assignments(
    projected_features: np.ndarray,
    unit_bias: np.ndarray,
    bin_width: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return contiguous assignments and their original modal hash values."""

    if not np.isfinite(bin_width) or bin_width <= 0:
        raise ValueError("bin_width must be a finite positive value")
    projected = np.asarray(projected_features, dtype=np.float32)
    bias = np.asarray(unit_bias, dtype=np.float32).reshape(1, -1)
    if projected.ndim != 2 or projected.shape[1] != bias.shape[1]:
        raise ValueError("projected_features and unit_bias dimensions disagree")

    bins = np.floor(projected / bin_width + bias).astype(np.int64)
    modal_hashes = _row_modes(bins)
    unique_hashes, assignments = np.unique(modal_hashes, return_inverse=True)
    return assignments.astype(np.int64), unique_hashes.astype(np.int64)


def find_bin_width(
    projected_features: np.ndarray,
    unit_bias: np.ndarray,
    target_nodes: int,
    *,
    initial_bin_width: float = 1.0,
    node_tolerance: int = 1,
    max_steps: int = 40,
) -> tuple[float, np.ndarray]:
    """Search Algorithm 3's bin width and return its best partition.

    The paper uses multiplicative updates (0.5 or 1.5).  This implementation
    first brackets the desired number of supernodes with multiplicative
    updates, then searches geometrically inside that bracket.  The closest
    observed partition is returned because hashing yields discrete ratios and
    an exact target is not always attainable.
    """

    num_nodes = int(np.asarray(projected_features).shape[0])
    if not 1 <= target_nodes <= num_nodes:
        raise ValueError("target_nodes must be in [1, num_nodes]")
    if node_tolerance < 0:
        raise ValueError("node_tolerance cannot be negative")

    cache: dict[float, tuple[np.ndarray, int]] = {}
    best_width = float(initial_bin_width)
    best_assignments: Optional[np.ndarray] = None
    best_error = num_nodes + 1

    def evaluate(width: float) -> tuple[np.ndarray, int]:
        nonlocal best_width, best_assignments, best_error
        width = float(np.clip(width, 1e-12, 1e12))
        key = float(f"{width:.14g}")
        if key not in cache:
            assignment, _ = hash_assignments(projected_features, unit_bias, key)
            count = int(assignment.max()) + 1
            cache[key] = (assignment, count)
            error = abs(count - target_nodes)
            if error < best_error or (error == best_error and key < best_width):
                best_width = key
                best_assignments = assignment
                best_error = error
        return cache[key]

    width = max(float(initial_bin_width), 1e-12)
    lower: Optional[float] = None  # smaller width, at least target_nodes
    upper: Optional[float] = None  # larger width, at most target_nodes

    for _ in range(max_steps // 2):
        _, count = evaluate(width)
        if abs(count - target_nodes) <= node_tolerance:
            break
        if count > target_nodes:
            lower = width
            width *= 1.5
        else:
            upper = width
            width *= 0.5
        if lower is not None and upper is not None:
            break

    if lower is not None and upper is not None:
        if lower > upper:
            lower, upper = upper, lower
        for _ in range(max_steps - len(cache)):
            width = float(np.sqrt(lower * upper))
            _, count = evaluate(width)
            if abs(count - target_nodes) <= node_tolerance:
                break
            if count > target_nodes:
                lower = width
            else:
                upper = width

    if best_assignments is None:
        best_assignments, _ = evaluate(initial_bin_width)
    return best_width, best_assignments.copy()


def _aggregate_features(x: np.ndarray, assignments: np.ndarray) -> np.ndarray:
    num_clusters = int(assignments.max()) + 1
    coarse = np.zeros((num_clusters, x.shape[1]), dtype=np.float32)
    np.add.at(coarse, assignments, x)
    counts = np.bincount(assignments, minlength=num_clusters).astype(np.float32)
    coarse /= counts[:, None]
    return coarse


def _aggregate_edges(
    edge_index: np.ndarray,
    edge_weight: np.ndarray,
    assignments: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    num_clusters = int(assignments.max()) + 1
    if edge_index.shape[1] == 0:
        loops = np.arange(num_clusters, dtype=np.int64)
        return np.stack((loops, loops)), np.ones(num_clusters, dtype=np.float32)

    coarse_src = assignments[edge_index[0]]
    coarse_dst = assignments[edge_index[1]]
    linear = coarse_src * num_clusters + coarse_dst
    unique_linear, inverse = np.unique(linear, return_inverse=True)
    coarse_weight = np.zeros(unique_linear.size, dtype=np.float32)
    np.add.at(coarse_weight, inverse, edge_weight)
    coarse_edges = np.stack(
        (unique_linear // num_clusters, unique_linear % num_clusters)
    ).astype(np.int64)
    return coarse_edges, coarse_weight


def coarsen_graph_ugc(
    node_features: np.ndarray,
    edge_index: np.ndarray,
    *,
    edge_weight: Optional[np.ndarray] = None,
    retain_ratio: float = 0.1,
    alpha: float = 0.5,
    num_projectors: int = 500,
    seed: int = 42,
    normalize_hash_features: bool = True,
    ratio_tolerance: float = 0.01,
    max_search_steps: int = 40,
) -> UGCResult:
    """Coarsen one attributed graph with UGC.

    ``retain_ratio`` is the fraction of nodes to keep.  The UGC paper usually
    reports the complementary *coarsening ratio* (for example, retaining 10%
    corresponds to 90% coarsening).
    """

    x, edges, weights = _validate_inputs(node_features, edge_index, edge_weight)
    if not 0.0 < retain_ratio <= 1.0:
        raise ValueError("retain_ratio must be in (0, 1]")

    target_nodes = min(x.shape[0], max(2, int(round(x.shape[0] * retain_ratio))))
    if x.shape[0] == 1:
        target_nodes = 1

    projected, bias = augmented_random_projection(
        x,
        edges,
        weights,
        alpha=alpha,
        num_projectors=num_projectors,
        seed=seed,
        normalize_features=normalize_hash_features,
    )
    tolerance_nodes = max(1, int(np.ceil(x.shape[0] * ratio_tolerance)))
    bin_width, assignments = find_bin_width(
        projected,
        bias,
        target_nodes,
        node_tolerance=tolerance_nodes,
        max_steps=max_search_steps,
    )

    coarse_features = _aggregate_features(x, assignments)
    coarse_edges, coarse_weights = _aggregate_edges(edges, weights, assignments)
    return UGCResult(
        assignments=assignments,
        coarse_features=coarse_features,
        coarse_edge_index=coarse_edges,
        coarse_edge_weight=coarse_weights,
        bin_width=bin_width,
        target_nodes=target_nodes,
        actual_nodes=coarse_features.shape[0],
        alpha=float(alpha),
        num_projectors=int(num_projectors),
    )
