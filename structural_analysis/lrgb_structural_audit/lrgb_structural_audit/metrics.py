"""CPU graph diagnostics. No Torch/PyG dependency and no graph reduction."""
from __future__ import annotations

from collections import Counter

import networkx as nx
import numpy as np
from scipy import sparse
from scipy.linalg import eigvalsh
from scipy.sparse.csgraph import laplacian
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr, wasserstein_distance

VERSION = "lrgb-structural-audit-v1"
WALK_STEPS = (1, 2, 4, 8, 16, 20)


def array(x, dtype=None):
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    return np.asarray(x, dtype=dtype)


def finite(x):
    try:
        return float(x) if np.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def safe_ratio(a, b):
    return finite(a / b) if b else None


def entropy(p):
    p = np.asarray(p, float)
    p = p[p > 0]
    if not len(p):
        return 0.0
    p = p / p.sum()
    return float(-(p * np.log(p)).sum())


def gini(x):
    x = np.sort(np.asarray(x, float))
    if not len(x) or x.sum() == 0:
        return 0.0
    return float(2 * np.dot(np.arange(1, len(x) + 1), x) / (len(x) * x.sum())
                 - (len(x) + 1) / len(x))


def stats(x):
    x = np.asarray(x, float)
    if not len(x):
        return {k: None for k in ("mean", "std", "min", "max", "median", "p95")}
    return dict(mean=float(x.mean()), std=float(x.std()), min=float(x.min()),
                max=float(x.max()), median=float(np.median(x)),
                p95=float(np.quantile(x, .95)))


def add_stats(out, prefix, x):
    out.update({prefix + "_" + k: v for k, v in stats(x).items()})


def correlation(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 2 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    return finite(spearmanr(a, b).statistic)


def graph_from_dict(raw):
    if not isinstance(raw, dict) or "node_feats" not in raw or "edge_index" not in raw:
        raise ValueError("Expected source dictionary with node_feats and edge_index")
    n = len(raw["node_feats"])
    if n < 1:
        raise ValueError("Empty graph")
    original_ei = array(raw["edge_index"])
    if original_ei.ndim != 2 or original_ei.shape[0] != 2:
        raise ValueError("edge_index must have shape [2,E]")
    ei = original_ei.astype(np.int64)
    if not np.array_equal(ei, original_ei):
        raise ValueError("Noninteger edge indices")
    if ei.size and (ei.min() < 0 or ei.max() >= n):
        raise ValueError("Out-of-range edge index")
    directed = set(zip(ei[0].tolist(), ei[1].tolist()))
    loops = sum(u == v for u, v in directed)
    missing_reverse = sum(u != v and (v, u) not in directed for u, v in directed)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    G.add_edges_from(sorted((u, v) for u, v in directed if u != v))
    meta = dict(stored_edge_entries=int(ei.shape[1]), unique_directed_entries=len(directed),
                duplicate_directed_entries=int(ei.shape[1] - len(directed)),
                stored_self_loop_entries=int(np.sum(ei[0] == ei[1])),
                distinct_self_loops=loops, asymmetric_directed_entries=missing_reverse)
    return G, ei, meta


def adjacency(G):
    # Always loop-free, unweighted, undirected: this is the declared topology view.
    return sparse.csr_matrix(nx.to_scipy_sparse_array(
        G, nodelist=range(len(G)), format="csr", dtype=np.float64))


def rwse_from_saved_edges(ei, n):
    """Unit-edge directed random walk INCLUDING saved diagonal edges.

    This is a mathematical diagnostic of diag(P^t). It uses source-row
    normalization, as in the inspected training AddRandomWalkPE call.
    Duplicated directed entries are rejected instead of guessing PyG semantics.
    """
    if len(set(zip(ei[0].tolist(), ei[1].tolist()))) != ei.shape[1]:
        raise ValueError("RWSE audit needs unique directed entries")
    A = sparse.csr_matrix((np.ones(ei.shape[1]), (ei[0], ei[1])), shape=(n, n))
    degree = np.asarray(A.sum(axis=1)).ravel()
    inverse = np.divide(1., degree, out=np.zeros(n), where=degree > 0)
    P = sparse.diags(inverse) @ A
    current = np.eye(n)
    result = []
    # Sparse-dense products avoid a sparse power becoming a huge sparse matrix.
    for step in range(1, max(WALK_STEPS) + 1):
        current = P @ current
        if step in WALK_STEPS:
            result.append(np.diag(current).copy())
    return np.stack(result, axis=1)


def spectrum(A, max_nodes):
    n = A.shape[0]
    if n > max_nodes:
        return None, None
    L = laplacian(A, normed=True).toarray()
    values = np.clip(eigvalsh(L, check_finite=False), 0., 2.)
    return values, L


def graph_metrics(raw, cfg):
    G, ei, m = graph_from_dict(raw)
    n, edges = len(G), G.number_of_edges()
    A = adjacency(G)
    degree = np.array([G.degree(i) for i in range(n)], float)
    components = list(nx.connected_components(G))
    component_sizes = sorted((len(c) for c in components), reverse=True)
    cc = len(components)
    m.update(nodes=n, edges=edges, connected_components=cc, connected=int(cc == 1),
             isolated_nodes=int(np.sum(degree == 0)),
             isolated_fraction=float(np.mean(degree == 0)),
             leaf_fraction=float(np.mean(degree == 1)),
             density=nx.density(G), largest_component_fraction=component_sizes[0] / n,
             component_size_entropy=entropy(component_sizes), cycle_rank=edges-n+cc,
             degree_gini=gini(degree), degree_cv=safe_ratio(degree.std(), degree.mean()),
             degree_hist_entropy=entropy(np.bincount(degree.astype(int))))
    add_stats(m, "degree", degree)
    clustering = np.array(list(nx.clustering(G).values()))
    add_stats(m, "clustering", clustering)
    m["transitivity"] = nx.transitivity(G)
    triangles = nx.triangles(G)
    m["triangles"] = sum(triangles.values()) // 3
    # Every 4-cycle contributes twice to pairs of common neighbors.
    wedges = sum(int(d * (d - 1) / 2) for d in degree)
    m["squares_exact"] = int(wedges <= cfg["max_wedges"])
    m["four_cycles"] = None
    if m["squares_exact"]:
        common = Counter()
        for v in G:
            neighbors = sorted(G[v])
            for j, u in enumerate(neighbors):
                for w in neighbors[j+1:]:
                    common[(u, w)] += 1
        m["four_cycles"] = sum(c*(c-1)//2 for c in common.values()) // 2
    basis = nx.cycle_basis(G)
    lengths = [len(c) for c in basis]
    m["cycle_basis_size"] = len(basis)
    add_stats(m, "cycle_basis_length", lengths)
    m["bridges"] = len(list(nx.bridges(G)))
    m["bridge_edge_fraction"] = m["bridges"] / edges if edges else 0.
    m["articulation_points"] = len(list(nx.articulation_points(G)))
    m["articulation_fraction"] = m["articulation_points"] / n
    bicomponents = list(nx.biconnected_components(G))
    m["biconnected_components"] = len(bicomponents)
    m["largest_biconnected_fraction"] = max(map(len, bicomponents), default=0) / n
    m["bipartite"] = int(nx.is_bipartite(G))
    core = np.array(list(nx.core_number(G).values()), float)
    add_stats(m, "core", core)
    m["degeneracy"] = int(core.max())
    assort = None
    if edges:
        pairs = np.array(list(G.edges()), dtype=int)
        x = np.r_[degree[pairs[:, 0]], degree[pairs[:, 1]]]
        y = np.r_[degree[pairs[:, 1]], degree[pairs[:, 0]]]
        if np.std(x) > 0 and np.std(y) > 0:
            assort = finite(np.corrcoef(x, y)[0, 1])
    m["degree_assortativity"] = assort
    add_stats(m, "average_neighbor_degree", list(nx.average_neighbor_degree(G).values()))
    # These are unnormalized rich-club densities, without a rewired null model.
    for threshold in (1, 2, 3, 4, 8):
        club = [v for v in G if G.degree(v) > threshold]
        m[f"rich_club_nodes_degree_gt{threshold}"] = len(club)
        m[f"rich_club_density_degree_gt{threshold}"] = nx.density(G.subgraph(club)) if len(club) >= 2 else None
    m["saved_weight_field_present"] = 0
    m["saved_out_strength_mean"] = None
    m["saved_out_strength_std"] = None
    for weight_key in ("edge_weight", "edge_weights"):
        if raw.get(weight_key) is not None:
            weights = array(raw[weight_key], float).reshape(-1)
            if len(weights) != ei.shape[1] or not np.isfinite(weights).all():
                raise ValueError(f"Invalid explicit {weight_key}")
            strength = np.bincount(ei[0], weights=weights, minlength=n)
            m["saved_weight_field_present"] = 1
            m["saved_out_strength_mean"] = float(strength.mean())
            m["saved_out_strength_std"] = float(strength.std())
            break
    rng = np.random.default_rng(cfg["seed"])
    sources = list(range(n)) if cfg["exact_paths"] or n <= cfg["path_sources"] else sorted(
        rng.choice(n, cfg["path_sources"], replace=False).tolist())
    m["path_sources"] = len(sources)
    m["paths_exact"] = int(len(sources) == n)
    lcc = max(components, key=len)
    total_distance = 0
    reachable_pairs = 0
    inverse_distance = 0.
    longest = 0
    lcc_ecc = []
    for u in sources:
        distances = nx.single_source_shortest_path_length(G, u)
        nonzero = [d for v, d in distances.items() if v != u]
        total_distance += sum(nonzero)
        reachable_pairs += len(nonzero)
        inverse_distance += sum(1. / d for d in nonzero)
        if u in lcc:
            eccentricity = max(distances.values())
            longest = max(longest, eccentricity)
            lcc_ecc.append(eccentricity)
    m["mean_reachable_path_length"] = safe_ratio(total_distance, reachable_pairs)
    m["reachable_pair_fraction"] = reachable_pairs / (len(sources)*(n-1)) if n > 1 else 1.
    m["global_efficiency"] = inverse_distance / (len(sources)*(n-1)) if n > 1 else 0.
    m["diameter_lcc_lower_bound"] = longest if lcc_ecc else None
    m["radius_lcc_upper_bound"] = min(lcc_ecc) if lcc_ecc else None
    m["lcc_distance_bounds_exact"] = int(set(lcc) <= set(sources))
    closeness = np.array(list(nx.closeness_centrality(G).values()), float)
    pivots = None if n <= cfg["betweenness_samples"] else cfg["betweenness_samples"]
    bc = nx.betweenness_centrality(G, k=pivots, seed=cfg["seed"], normalized=True)
    betweenness = np.array([bc[i] for i in range(n)])
    m["betweenness_exact"] = int(pivots is None)
    m["betweenness_pivots"] = n if pivots is None else pivots
    pr = nx.pagerank(G, alpha=.85, tol=1e-10, max_iter=1000)
    pagerank = np.array([pr[i] for i in range(n)])
    for key, vals in (("closeness", closeness), ("betweenness", betweenness),
                      ("pagerank", pagerank)):
        add_stats(m, key, vals)
        m[key + "_gini"] = gini(vals)
    m["louvain_communities"] = None
    m["louvain_modularity"] = None
    m["maximum_edge_truss"] = None
    m["triangle_truss_edge_fraction"] = None
    if cfg["extended"] and edges:
        communities = nx.community.louvain_communities(G, seed=cfg["seed"], weight=None)
        m["louvain_communities"] = len(communities)
        m["louvain_modularity"] = nx.community.modularity(G, communities, weight=None)
        maximum_truss = 2
        m["triangle_truss_edge_fraction"] = 0.
        H = G
        for order in range(3, int(degree.max())+2):
            H = nx.k_truss(H, order)
            if not H.number_of_edges():
                break
            maximum_truss = order
            if order == 3:
                m["triangle_truss_edge_fraction"] = H.number_of_edges()/edges
        m["maximum_edge_truss"] = maximum_truss
    spec, L = spectrum(A, cfg["spectral_max_nodes"])
    m["full_spectrum_computed"] = int(spec is not None)
    m["normalized_laplacian_lambda2"] = finite(spec[1]) if spec is not None and n > 1 else None
    m["normalized_laplacian_lambda_max"] = finite(spec[-1]) if spec is not None else None
    if spec is not None:
        for t in (1, 5, 10):
            m[f"heat_trace_per_node_t{t}"] = float(np.exp(-t*spec).mean())
    else:
        for t in (1, 5, 10):
            m[f"heat_trace_per_node_t{t}"] = None
    rw = None
    m["saved_edge_rwse_computed"] = 0
    if n <= cfg["spectral_max_nodes"] and not m["duplicate_directed_entries"]:
        rw = rwse_from_saved_edges(ei, n)
        m["saved_edge_rwse_computed"] = 1
    for j, step in enumerate(WALK_STEPS):
        m[f"rwse_mean_step{step}"] = float(rw[:, j].mean()) if rw is not None else None
    m["simple_diagnostic_self_loops_removed"] = m["distinct_self_loops"]
    profiles = {"degree_counts": np.bincount(degree.astype(int)).tolist(),
                "cycle_basis_length_counts": dict(Counter(lengths)),
                "normalized_laplacian_spectrum": spec.tolist() if spec is not None else None}
    aux = dict(G=G, A=A, degree=degree, core=core, closeness=closeness,
               betweenness=betweenness, pagerank=pagerank, basis=basis,
               spectrum=spec, laplacian=L, rwse=rw)
    return m, profiles, aux


def distribution_comparison(x, y, weights=None):
    x, y = np.asarray(x, float), np.asarray(y, float)
    # Both integer degree distributions have the same complete support.
    support = int(max(x.max(initial=0), y.max(initial=0))) + 1
    p = np.bincount(x.astype(int), minlength=support).astype(float)
    q = np.bincount(y.astype(int), weights=weights, minlength=support).astype(float)
    p /= p.sum()
    q /= q.sum()
    return dict(degree_TVD=float(np.abs(p-q).sum()/2),
                degree_JS_distance=float(jensenshannon(p, q, base=2)),
                degree_Wasserstein=float(wasserstein_distance(x, y, v_weights=weights)))


def pair_metrics(fine, coarse, assignment, f, c, cfg):
    n, k = len(fine["node_feats"]), len(coarse["node_feats"])
    a = np.asarray(assignment, np.int64)
    mass = np.bincount(a, minlength=k).astype(float)
    out = dict(node_retention=k/n, node_reduction_percent=100*(1-k/n),
               edge_retention=safe_ratio(c["G"].number_of_edges(), f["G"].number_of_edges()),
               cluster_mass_gini=gini(mass))
    add_stats(out, "cluster_mass", mass)
    out.update(distribution_comparison(f["degree"], c["degree"]))
    out.update({"mass_weighted_"+key: val for key, val in
                distribution_comparison(f["degree"], c["degree"], mass).items()})
    d0, d1 = f["degree"], c["degree"]
    normalized0 = d0 / d0.mean() if d0.mean() else d0
    normalized1 = d1 / d1.mean() if d1.mean() else d1
    out["mean_scaled_degree_Wasserstein"] = float(wasserstein_distance(normalized0, normalized1))
    for key in ("degree", "core", "closeness", "betweenness", "pagerank"):
        lifted = c[key][a]
        original = f[key]
        out[key+"_lifted_spearman"] = correlation(original, lifted)
        out[key+"_lifted_MAE"] = float(np.abs(original-lifted).mean())
    distributed_pagerank = c["pagerank"][a]/mass[a]
    out["pagerank_mass_distributed_MAE"] = float(np.abs(f["pagerank"]-distributed_pagerank).mean())
    out["pagerank_mass_distributed_spearman"] = correlation(f["pagerank"], distributed_pagerank)
    # This is a partition diagnostic, not a chemical validity guarantee.
    induced_components = [nx.number_connected_components(f["G"].subgraph(np.flatnonzero(a == j)))
                          for j in range(k)]
    out["disconnected_cluster_fraction"] = float(np.mean(np.array(induced_components) > 1))
    out["cluster_induced_components_max"] = max(induced_components)
    labels = array(fine["node_feats"])[:, 0]
    atom_entropies, purities = [], []
    for j in range(k):
        _, counts = np.unique(labels[a == j], return_counts=True)
        atom_entropies.append(entropy(counts))
        purities.append(counts.max()/counts.sum())
    out["mass_weighted_atom_type_entropy"] = float(np.average(atom_entropies, weights=mass))
    out["mass_weighted_atom_type_purity"] = float(np.average(purities, weights=mass))
    mapped_edges = Counter()
    internal = 0
    for u, v in f["G"].edges():
        x, y = int(a[u]), int(a[v])
        if x == y:
            internal += 1
        else:
            mapped_edges[tuple(sorted((x, y)))] += 1
    coarse_edges = {tuple(sorted(e)) for e in c["G"].edges()}
    out["original_edges_internal_fraction"] = internal/f["G"].number_of_edges() if f["G"].number_of_edges() else 0.
    out["missing_original_intercluster_edges"] = len(set(mapped_edges)-coarse_edges)
    out["coarse_edges_without_original_support"] = len(coarse_edges-set(mapped_edges))
    add_stats(out, "original_bond_multiplicity_per_coarse_edge", list(mapped_edges.values()))
    boundary_strength = np.zeros(k)
    for (u, v), multiplicity in mapped_edges.items():
        boundary_strength[u] += multiplicity
        boundary_strength[v] += multiplicity
    # A reconstructed bond-count diagnostic, NOT the stored propagation weights.
    out["reconstructed_boundary_strength_per_cluster_mean"] = float(boundary_strength.mean())
    out["reconstructed_boundary_strength_per_atom_mean"] = float(boundary_strength.sum()/n)
    collapsed = sum(len(set(a[cycle])) == 1 for cycle in f["basis"])
    quotient_cycles = 0
    for cycle in f["basis"]:
        seq = [int(a[u]) for u in cycle]
        compressed = [seq[0]]
        for j in seq[1:]:
            if j != compressed[-1]:
                compressed.append(j)
        if len(compressed) > 1 and compressed[0] == compressed[-1]:
            compressed.pop()
        if len(compressed) >= 3 and len(set(compressed)) == len(compressed):
            quotient_cycles += int(all(c["G"].has_edge(compressed[t], compressed[(t+1) % len(compressed)])
                                       for t in range(len(compressed))))
    out["original_basis_cycles_fully_contracted_fraction"] = safe_ratio(collapsed, len(f["basis"]))
    out["original_basis_cycles_projecting_to_simple_cycles_fraction"] = safe_ratio(quotient_cycles, len(f["basis"]))
    if f["spectrum"] is not None and c["spectrum"] is not None:
        out["normalized_laplacian_spectrum_Wasserstein"] = float(wasserstein_distance(f["spectrum"], c["spectrum"]))
        C = sparse.csr_matrix((1/np.sqrt(mass[a]), (a, np.arange(n))), shape=(k, n))
        projected = np.asarray(C @ f["laplacian"] @ C.T)
        target = c["laplacian"]
        denom = np.linalg.norm(projected, "fro")
        out["projected_normalized_laplacian_relative_Frobenius"] = safe_ratio(np.linalg.norm(target-projected, "fro"), denom)
        rng = np.random.default_rng(cfg["seed"])
        probes = rng.normal(size=(k, cfg["energy_probes"]))
        fine_energy = np.sum(probes * (projected @ probes), axis=0)
        coarse_energy = np.sum(probes * (target @ probes), axis=0)
        valid = fine_energy > 1e-12
        out["probe_Dirichlet_energy_mean_relative_error"] = float(np.mean(np.abs(coarse_energy[valid]-fine_energy[valid])/fine_energy[valid])) if valid.any() else None
    else:
        for key in ("normalized_laplacian_spectrum_Wasserstein", "projected_normalized_laplacian_relative_Frobenius", "probe_Dirichlet_energy_mean_relative_error"):
            out[key] = None
    for j, step in enumerate(WALK_STEPS):
        error = None
        if f["rwse"] is not None and c["rwse"] is not None:
            error = float(np.abs(f["rwse"][:, j] - c["rwse"][a, j]).mean())
        out[f"rwse_lifted_MAE_step{step}"] = error
    # Compare the same sampled ORIGINAL node pairs, using membership to map them.
    rng = np.random.default_rng(cfg["seed"])
    size = min(cfg["distance_pairs"], n*(n-1)//2)
    pairs = set()
    while len(pairs) < size:
        u, v = sorted(rng.choice(n, 2, replace=False).tolist())
        pairs.add((u, v))
    distances0, distances1 = [], []
    lost = 0
    fine_dist, coarse_dist = {}, {}
    for u, v in sorted(pairs):
        if u not in fine_dist:
            fine_dist[u] = nx.single_source_shortest_path_length(f["G"], u)
        u1, v1 = int(a[u]), int(a[v])
        if u1 not in coarse_dist:
            coarse_dist[u1] = nx.single_source_shortest_path_length(c["G"], u1)
        d0, d1 = fine_dist[u].get(v), coarse_dist[u1].get(v1)
        lost += int(d0 is not None and d1 is None)
        if d0 is not None and d1 is not None:
            distances0.append(d0)
            distances1.append(d1)
    out["mapped_distance_pairs_sampled"] = size
    out["mapped_distance_pairs_both_reachable"] = len(distances0)
    out["mapped_distance_pairs_connectivity_lost"] = lost
    if distances0:
        x, y = np.asarray(distances0, float), np.asarray(distances1, float)
        out["mapped_hop_distance_MAE"] = float(np.abs(x-y).mean())
        out["mapped_hop_distance_spearman"] = correlation(x, y)
        scale = float(x @ y / (y @ y)) if y @ y else None
        out["fitted_coarse_hop_scale"] = scale
        out["mapped_hop_distance_fitted_scale_NRMSE"] = float(np.sqrt(np.mean((x-scale*y)**2))/x.mean()) if scale is not None else None
    else:
        for key in ("mapped_hop_distance_MAE", "mapped_hop_distance_spearman", "fitted_coarse_hop_scale", "mapped_hop_distance_fitted_scale_NRMSE"):
            out[key] = None
    return out


def validate_membership(fine, coarse):
    n, k = len(fine["node_feats"]), len(coarse["node_feats"])
    raw = coarse.get("assignments", coarse.get("cluster"))
    if raw is None:
        raise ValueError("Missing saved assignments/cluster; cannot align graph pair")
    raw = array(raw).reshape(-1)
    a = raw.astype(np.int64)
    if len(a) != n or not np.array_equal(raw, a) or a.min() < 0 or a.max() >= k:
        raise ValueError("Invalid membership array")
    mass = np.bincount(a, minlength=k)
    if np.any(mass == 0):
        raise ValueError("Empty cluster")
    saved_mass = coarse.get("node_mass", coarse.get("coarse_node_size"))
    if saved_mass is not None and not np.allclose(array(saved_mass).reshape(-1), mass):
        raise ValueError("Membership/node mass mismatch")
    if not np.array_equal(array(fine["labels"]).reshape(-1), array(coarse["labels"]).reshape(-1)):
        raise ValueError("Fine/coarse graph label mismatch")
    if fine.get("hash") is not None and coarse.get("hash") is not None and str(fine["hash"]) != str(coarse["hash"]):
        raise ValueError("Fine/coarse hash mismatch")
    return a


DEFAULTS = dict(seed=42, path_sources=64, exact_paths=False,
                betweenness_samples=32, spectral_max_nodes=512,
                distance_pairs=128, energy_probes=16,
                max_wedges=1_000_000, extended=False)
