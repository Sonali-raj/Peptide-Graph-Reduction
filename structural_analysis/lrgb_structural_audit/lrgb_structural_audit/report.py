"""Produce per-graph tables, coverage-aware summaries and static figures."""
from collections import defaultdict, Counter
import csv
import json
from pathlib import Path

import numpy as np

METHODS = ("Original", "UGC", "SCAL", "NOPE", "GW-KGC", "GB-CGNN")


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def summarize(out):
    out = Path(out)
    manifest = json.loads((out/"manifest.json").read_text())
    if manifest["status"] not in ("complete", "sample_complete"):
        raise ValueError("Audit is incomplete or failed; resolve it before generating comparison reports")
    values = defaultdict(list)
    pair_values = defaultdict(list)
    per_graph, pairs = [], []
    histograms = defaultdict(Counter)
    by_id = {}
    methods = ["Original"] + list(manifest["signature"]["methods"])
    for method in methods:
        for sid in manifest["signature"]["selected_sample_ids"]:
            fold, index = sid.split("/")
            path = out/"records"/method/f"{fold}_{int(index):06d}.json"
            r = json.loads(path.read_text())
            if r["sample_id"] != sid or r["method"] != method:
                raise ValueError(f"Mismatched record: {path}")
            row = dict(method=method, sample_id=sid, **r["metrics"])
            per_graph.append(row)
            for key, value in r["metrics"].items():
                if value is None:
                    values[(method, key)]  # Keep an explicit zero-coverage summary.
                if isinstance(value, (float, int)) and np.isfinite(value):
                    values[(method, key)].append(value)
            for degree, count in enumerate(r["profiles"]["degree_counts"]):
                histograms[method][degree] += count
            if method == "Original":
                by_id[sid] = r["metrics"]
            else:
                pr = dict(method=method, sample_id=sid, **r["pair"])
                for key, value in r["metrics"].items():
                    original = by_id[sid].get(key)
                    if isinstance(value, (float, int)) and isinstance(original, (float, int)):
                        pr["delta_"+key] = value-original
                        pr["relative_error_"+key] = abs(value-original)/abs(original) if original != 0 else None
                pairs.append(pr)
                for key, value in pr.items():
                    if value is None:
                        pair_values[(method, key)]
                    if isinstance(value, (float, int)) and np.isfinite(value):
                        pair_values[(method, key)].append(value)
    total = manifest["training_graphs"]

    def summaries(collection):
        rows = []
        for (method, metric), vals in sorted(collection.items()):
            x = np.asarray(vals, float)
            if not len(x):
                rows.append(dict(method=method, metric=metric, valid_graphs=0,
                                 total_graphs=total, valid_fraction=0., mean=None,
                                 std=None, median=None, p05=None, p95=None))
                continue
            rows.append(dict(method=method, metric=metric, valid_graphs=len(x),
                             total_graphs=total, valid_fraction=len(x)/total,
                             mean=float(x.mean()), std=float(x.std()),
                             median=float(np.median(x)), p05=float(np.quantile(x, .05)),
                             p95=float(np.quantile(x, .95))))
        return rows

    summaries_graph = summaries(values)
    summaries_pair = summaries(pair_values)
    write_csv(out/"per_graph_properties.csv", per_graph)
    write_csv(out/"paired_changes.csv", pairs)
    write_csv(out/"summary_properties.csv", summaries_graph)
    write_csv(out/"summary_distortion.csv", summaries_pair)
    base_nodes = sum(values[("Original", "nodes")])
    base_edges = sum(values[("Original", "edges")])
    retention = []
    for method in methods:
        ns = sum(values[(method, "nodes")])
        es = sum(values[(method, "edges")])
        retention.append(dict(method=method, graphs=total, total_nodes=ns, total_simple_edges=es,
                              aggregate_node_retention=ns/base_nodes,
                              aggregate_edge_retention=es/base_edges if base_edges else None,
                              node_reduction_percent=100*(1-ns/base_nodes),
                              full_training_set=manifest["full_training_set"]))
    write_csv(out/"retention.csv", retention)
    grouped = defaultdict(dict)
    for row in summaries_graph:
        grouped[row["metric"]][row["method"]] = row
    wide = []
    for metric, group in sorted(grouped.items()):
        row = dict(property=metric)
        for method in methods:
            stats = group.get(method)
            row[method+" mean +/- SD"] = f"{stats['mean']:.6g} +/- {stats['std']:.6g}" if stats and stats["valid_graphs"] else "undefined/not computed"
            row[method+" valid graphs"] = stats["valid_graphs"] if stats else 0
        wide.append(row)
    write_csv(out/"comparison_table.csv", wide)
    hd = []
    for method in methods:
        count = sum(histograms[method].values())
        for degree, number in sorted(histograms[method].items()):
            hd.append(dict(method=method, degree=degree, nodes=number, probability=number/count))
    write_csv(out/"pooled_degree_distribution.csv", hd)
    try:
        figures(out, methods, grouped, summaries_pair, histograms)
    except ImportError as exc:
        print(f"CSV reports saved; plotting dependency unavailable: {exc}", flush=True)
    note = "FULL TRAINING SET" if manifest["full_training_set"] else "SUBSET ONLY"
    (out/"REPORT.md").write_text(
        f"# LRGB saved-graph structural audit\n\n{note}: {total} training graph IDs.\n\n"
        "Original validation and test graphs are excluded. This compares the training representations behind the recorded experiment.\n\n"
        "`comparison_table.csv`: property means and population SD with defined-value coverage.\n"
        "`summary_distortion.csv`: paired distortion and raw scalar changes; lower distortion is not automatically better prediction.\n"
        "`retention.csv`: sums across graphs, distinct from the mean of per-graph ratios.\n"
        "`per_graph_properties.csv` and `paired_changes.csv`: graph-level measurements for independent checks.\n\n"
        "Missing assortativity/correlation values are mathematically undefined, not zero. Spectral/RWSE coverage is limited by the declared node cap. "
        "Path/centrality approximation flags are in each record. A higher clustering, centrality, or modularity value is not in itself evidence of better preservation. "
        "All graph-level scalar summaries weight graphs equally; the pooled degree distribution weights nodes equally.\n\n"
        "Simple topology removes loops, merges reverse edge storage and ignores propagation weights. RWSE uses stored unit directed edges with their saved diagonal entries. "
        "Do not identify a cycle basis with chemical SSSR rings or infer residue alignment from atom-type purity.\n")
    print(f"Reports saved: {out}/comparison_table.csv and summary_distortion.csv ({note})", flush=True)


def figures(out, methods, grouped, paired, histograms):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    folder = out/"figures"
    folder.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 4))
    for method in methods:
        h = histograms[method]
        x = sorted(h)
        p = np.array([h[v] for v in x], float)
        ax.plot(x, p/p.sum(), marker=".", label=method)
    ax.set(xlabel="Unweighted degree", ylabel="Pooled node probability", yscale="log")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(folder/"degree_distribution.png", dpi=200)
    plt.close(fig)
    chosen = ["nodes", "edges", "degree_mean", "largest_component_fraction", "cycle_rank", "clustering_mean", "degree_assortativity", "global_efficiency", "articulation_fraction"]
    fig, axes = plt.subplots(3, 3, figsize=(12, 10))
    for ax, key in zip(axes.ravel(), chosen):
        ys = [grouped.get(key, {}).get(m, {}).get("mean", np.nan) for m in methods]
        ys = [v if v is not None else np.nan for v in ys]
        ax.bar(range(len(methods)), ys, color=["#555555"]+["#70a7d3"]*(len(methods)-1))
        ax.set_xticks(range(len(methods)), methods, rotation=65, ha="right", fontsize=7)
        ax.set_title(key.replace("_", " "), fontsize=9)
    fig.tight_layout()
    fig.savefig(folder/"structural_properties.png", dpi=200)
    plt.close(fig)
    lookup = {(r["method"], r["metric"]): r["mean"] for r in paired}
    metrics = ["degree_TVD", "mass_weighted_degree_TVD", "degree_JS_distance", "mean_scaled_degree_Wasserstein", "normalized_laplacian_spectrum_Wasserstein", "rwse_lifted_MAE_step2", "rwse_lifted_MAE_step20", "disconnected_cluster_fraction", "original_basis_cycles_fully_contracted_fraction"]
    reduced = methods[1:]
    data = np.array([[lookup.get((m, key), np.nan) for key in metrics] for m in reduced], dtype=float)
    fig, ax = plt.subplots(figsize=(12, max(2.5, .6*len(reduced))))
    im = ax.imshow(data, aspect="auto", cmap="Blues")
    ax.set_yticks(range(len(reduced)), reduced)
    ax.set_xticks(range(len(metrics)), [x.replace("_", " ") for x in metrics], rotation=60, ha="right", fontsize=8)
    for i in range(len(reduced)):
        for j in range(len(metrics)):
            ax.text(j, i, "NA" if not np.isfinite(data[i, j]) else f"{data[i,j]:.3g}", ha="center", va="center", fontsize=7)
    fig.colorbar(im, ax=ax, label="Raw distortion value (different units across columns)")
    fig.tight_layout()
    fig.savefig(folder/"paired_distortion.png", dpi=200)
    plt.close(fig)
