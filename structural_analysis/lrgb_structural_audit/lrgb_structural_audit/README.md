# Structural audit of the exact LRGB Table 1 training graphs

This package compares **Original, UGC, SCAL, NOPE, GW-KGC and GB-CGNN** using the recorded training graph IDs and saved partitions behind the supplied table. It measures a broad, explicitly defined collection of structural properties. It does not claim to compute every graph invariant or to establish why a model performed better.

It reads existing files and writes a new audit directory. It does not train a model, run coarsening, alter the graph caches, load ProtT5, or use CUDA. Original validation/test graphs are not included in the structural comparison because these were not coarsened in this experiment.

## Install location and commands

Place `lrgb_structural_audit.zip` in:

```text
/home/sonali/my_conda_project/Application/Coarsening/
```

Then:

```bash
cd /home/sonali/my_conda_project/Application/Coarsening
unzip -o lrgb_structural_audit.zip
conda activate prott5-gine

python -c 'import torch, numpy, scipy, networkx, matplotlib; print("Dependencies OK")'
```

If a dependency is missing, install the missing package in the existing environment. The audit requires NetworkX >=3.2. `requirements.txt` lists the non-Torch dependencies; it deliberately does not reinstall Torch or CUDA.

### Preflight: exact recorded paths and graph IDs

```bash
python lrgb_structural_audit/audit.py --preflight-only
```

This prints the actual graph directories from your manifests. It checks the original cache checksum, every selected method's saved file coverage, matching training ID order, and up to three graph membership/label schemas per method. Full coarsened source-byte digest verification occurs in the full audit, not in this preliminary check.

### Smoke test: the first 8 original training graph IDs and all five methods

```bash
python -u lrgb_structural_audit/audit.py \
  --limit 8 --workers 2 --extended \
  --out runs/lrgb_structure_smoke
```

This is explicitly marked `sample_complete`, not a full-dataset result. Source digests for the complete training set cannot be certified from a prefix. Do not put smoke averages in the paper as full-dataset measurements.

### Full audit

```bash
nohup python -u lrgb_structural_audit/audit.py \
  --workers 2 --extended \
  --out runs/lrgb_structure_full \
  > lrgb_structure_full.log 2>&1 < /dev/null &

tail -F lrgb_structure_full.log
```

The expected final message is `FULL AUDIT COMPLETE`. Progress counts original graph IDs, each processed across Original plus the five selected methods. Graphs are paired by the training cache's actual `sample_id`, not by a guessed official count or sorted directory position. Sequence filtering in the original experiment may mean the actual retained training count differs from 10,873; the manifest records the actual count.

Two CPU workers and a bounded task queue are the default. Only one original graph and its method variants are analyzed per task. The original raw cache is loaded in the parent, not copied as a complete global cache into every worker. Runtime depends on graph sizes and enabled properties; no full-dataset timing estimate is claimed.

To resume the exact same full run after interruption:

```bash
nohup python -u lrgb_structural_audit/audit.py \
  --workers 2 --extended --resume \
  --out runs/lrgb_structure_full \
  >> lrgb_structure_full.log 2>&1 < /dev/null &
```

Use a fresh output directory when changing metrics, node caps, methods or the selected graph subset. A source/configuration mismatch causes a stop; completed records are not silently reused against different graphs.

To regenerate CSV/plots from a completed audit without recomputing metrics:

```bash
python lrgb_structural_audit/audit.py \
  --summarize-only --out runs/lrgb_structure_full
```

## Exact input resolution and provenance

Default project:

```text
/home/sonali/my_conda_project/Application/Coarsening/lrgb_coarse_best
```

The program reads:

1. `runs/coarse_best_seed42/experiment.json`: selects the recorded original baseline cache. The default is its `baseline` path followed by `prepared/LRGB.pt`.
2. `runs/coarse_best_seed42/selected_paths.json`: saved SCAL, NOPE, GW-KGC and GB-CGNN directories.
3. **`runs/ugc_r0p5_best_seed42/ugc_r05_paths.json`: the separate UGC 50% directory. This overrides the old UGC selection in the main comparison.**
4. Each method run's `METHOD/prepared/LRGB.pt`: recorded training IDs, retention and content digest.

Original graphs are read from the original experiment's audited `raw['train']` cache. Each selected coarse graph is loaded from `Fold1_XXXXXX.pt` using the corresponding original local training ID. The inspected `coarse_data.py` format requires `node_feats`, `edge_index`, `labels` and `assignments` or `cluster`; masses are checked when present. Labels and original/coarse hashes are compared, and no missing assignment is reconstructed by a new algorithm.

For a full audit, the program reproduces the original cache content digest and the exact `coarse-best-v1` byte digests used by the inspected training adapter. Changed saved inputs, incompatible cache versions, or mismatched graph IDs cause a failure. If your workstation code/cache format differs from that package version, provide the current loader rather than bypassing these checks.

Optional path overrides:

```bash
python lrgb_structural_audit/audit.py \
  --project /absolute/path/to/lrgb_coarse_best \
  --coarse-run /absolute/path/to/coarse_best_seed42 \
  --ugc-run /absolute/path/to/ugc_r0p5_best_seed42 \
  --out /absolute/path/to/new_audit
```

`--baseline` explicitly overrides the recorded original baseline directory. Matching the source digests is still required. `--methods SCAL NOPE GW-KGC GB-CGNN` can restrict a diagnostic audit, but the default compares all five methods.

## Properties and definitions

Most conventional topology measurements use a **simple, undirected, unweighted graph**: reverse storage entries are counted as one edge, self-loops are removed, and isolated nodes are retained. Saved edge entries, duplicates, asymmetry and loops are separately reported. These diagnostic transformations do not modify the saved graph or claim to reproduce every predictor's edge semantics.

| Family | Measurements |
|---|---|
| Size and representation | Nodes, unique undirected edges, stored directed entries, duplicates, asymmetry, self-loops, density, node/edge retention |
| Degree distribution | Mean, SD, minimum, maximum, median, 95th percentile, CV, Gini, histogram entropy, leaves, isolates, pooled distributions |
| Degree preservation | Paired TVD, Jensen--Shannon **distance**, Wasserstein distance; mass-weighted coarse distributions; mean-scaled degree Wasserstein |
| Connectivity | Connected components, connectedness, largest-component fraction, component-size entropy, bridges, articulation points, biconnected components |
| Neighborhoods and cycles | Local clustering summaries, transitivity, triangles, 4-cycles, cycle rank `m-n+c`, cycle-basis size and lengths, bipartiteness |
| Cores and structural roles | Core-number summaries, degeneracy, degree assortativity, average neighbor degree, raw rich-club densities at declared degree thresholds |
| Centrality | Closeness, betweenness, PageRank; distribution summaries and Gini; membership-lifted rank correlation and MAE |
| Paths | Mean reachable hop length, reachable-pair fraction, global efficiency, largest-component diameter lower bound and radius upper bound |
| Paired path preservation | Same original node pairs mapped through memberships: connectivity loss, hop-distance MAE, rank correlation, fitted hop-scale and residual NRMSE |
| Spectral | Full normalized-Laplacian spectrum up to the node cap, lambda2, largest eigenvalue, heat traces, empirical spectral Wasserstein distance |
| Membership-aware spectral distortion | `||L_c - C L_f C^T||_F / ||C L_f C^T||_F`, with orthonormal membership rows `C[j,i]=1/sqrt(cluster_mass[j])`; random lifted-signal Dirichlet-energy errors |
| RWSE | Mean return probabilities and lifted original/coarse MAE at steps 1, 2, 4, 8, 16, 20 on the **saved directed unit-edge representation, including saved loops** |
| Partition diagnostics | Cluster masses, disconnected-cluster fraction, missing/unsupported intercluster edges, internal-bond fraction, original-bond multiplicity per coarse edge |
| Attribute/chemistry diagnostics | Original atom-type entropy and purity within clusters; fully contracted original basis cycles and basis cycles projecting to simple quotient cycles |
| Explicit saved weights | Presence of an explicit `edge_weight`/`edge_weights` vector and stored outgoing-strength summaries; no inference that these are physical bond counts |
| Extended (`--extended`) | Louvain community count/modularity, maximum edge truss and fraction of edges in the 3-truss |

Saved 14-column bond features are **not** mistaken for scalar edge weights. A separately named reconstructed boundary-strength diagnostic uses original intercluster bond multiplicities. It is not a substitute for a method's saved propagation weights.

### Approximation and cost controls

- `--path-sources 64`: BFS path summaries use all sources for graphs with at most 64 nodes and a deterministic uniform sample otherwise. Approximation flags and sample counts are recorded. `--exact-paths` uses all sources; it may be much slower.
- `--betweenness-samples 32`: exact Brandes betweenness for graphs with at most 32 nodes; pivot approximation otherwise. Different graph sizes can therefore have different exactness flags.
- `--distance-pairs 128`: uniformly sampled unordered original node pairs for the membership-aware distance comparison. Pairs in the same supernode have coarse distance zero and are not discarded.
- `--spectral-max-nodes 512`: full eigenspectra, projected spectral comparisons and dense RWSE matrices are computed only when both necessary graph sizes meet this cap. Excluded values are explicitly missing and coverage is reported. Raising this cap increases time and memory.
- Exact 4-cycle counts are skipped when the number of neighbor wedges exceeds 1,000,000; the exactness flag records this.
- Louvain is stochastic with fixed seed 42 by default and is enabled only with `--extended`.

No timer or arbitrary clipping silently turns missing expensive results into zeros. Undefined Pearson/Spearman statistics, zero-denominator relative errors and unavailable cycle fractions are also missing. Their defined-value counts appear in the summary tables.

## Outputs

| File | Purpose |
|---|---|
| `manifest.json` | Exact inputs, graph IDs, settings, full/subset status and source-digest verification |
| `retention.csv` | Actual aggregate nodes/edges and retention, with the graph count |
| `comparison_table.csv` | Original and five coarsening methods, property mean +/- population SD and valid counts |
| `summary_properties.csv` | Tidy summaries including median, 5th/95th percentiles and coverage |
| `summary_distortion.csv` | Paired preservation diagnostics, scalar deltas and relative errors |
| `per_graph_properties.csv` | Per-graph structural metrics |
| `paired_changes.csv` | Per-original/coarse-pair changes and distortion |
| `pooled_degree_distribution.csv` | Node-weighted pooled degree distributions |
| `records/METHOD/Fold1_XXXXXX.json` | Resumable individual records, profiles and source hashes |
| `figures/degree_distribution.png` | Pooled degree-distribution comparison |
| `figures/structural_properties.png` | Selected raw property means |
| `figures/paired_distortion.png` | Descriptive paired distortion values; different columns can have different units |
| `REPORT.md` | Scope and interpretation reminders |

Property summaries weight graphs equally. Pooled degree histograms weight nodes equally. Aggregate retention divides total coarse nodes by total original nodes; it differs from the average of per-graph retention ratios. Original properties are computed once for each task and reused across the five method comparisons.

Centrality lifting assigns each supernode's scalar to its member atoms. For PageRank, an additional **mass-distributed** comparison divides cluster PageRank by cluster mass before lifting, so the lifted probabilities sum to one. The raw and mass-distributed versions are explicitly separate diagnostics.

## Research interpretation

- **GB-CGNN's recorded 7.60% retention is a different compression budget.** Report actual retention beside structural results; do not interpret its larger raw change as a controlled comparison at 50% retention.
- Higher clustering, degree, modularity or centrality is not inherently better. Preservation concerns changes relative to matched original graphs and the downstream task.
- Raw degree distributions and mean-scaled distributions answer different questions. The latter tests distribution shape after removing mean-degree scale; it does not prove exact degree preservation.
- Projected spectral distortion is a declared diagnostic for these representations, not Chen et al.'s theoretical bound or a measurement of GW distance. Heat/spectrum distribution agreement does not guarantee vertex-wise correspondence.
- RWSE is a mathematical saved-topology comparison in float64. It matches the unit-edge source-row normalization of the inspected transform, but is not a bitwise reproduction of Torch float32 calculations.
- A graph's `m-n+c` is its first Betti number when treated as a **one-dimensional graph complex**. It is not the Betti number of the flag/clique complex. This package does not compute persistent homology or higher-dimensional cavities.
- A cycle basis is not the chemical SSSR ring set. A fully contracted original basis cycle is not a chemically preserved quotient ring. Basis-cycle projection statistics are explicitly basis-dependent.
- Atom-type purity is not a chemical-validity score; chemically meaningful groups often contain different atom types. Residue alignment and physical 3D backbone preservation are not measured because the audited caches do not expose residue assignments or 3D coordinates.
- No exhaustive graphlet enumeration, exact all-pairs betweenness on every graph, global minimum cut/vertex connectivity, or optimal graph correspondence is claimed. These can require additional specialized runs.
- Structural association with predictive performance is not evidence of causality. Keep the prediction-table protocol and graph subset fixed when interpreting patterns.

## Validation performed

Run the supplied tests in an environment with the listed dependencies and existing Torch:

```bash
python lrgb_structural_audit/test_toy.py
```

Tests cover identity-map zero distortion, path invariants, known cycle/triangle/4-cycle counts, self-loop handling, disconnected-cluster detection, undefined statistics, invalid memberships, the separate UGC 50% path, full-vs-subset status, source-digest verification, multiprocessing, resume and changed-source rejection. These are toy integration checks; the workstation's full LRGB files were not available in the delivery environment.

Definitions and API references:

- https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.centrality.betweenness_centrality.html
- https://networkx.org/documentation/stable/reference/algorithms/generated/networkx.algorithms.cycles.cycle_basis.html
- https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.csgraph.laplacian.html
- https://pytorch-geometric.readthedocs.io/en/latest/_modules/torch_geometric/transforms/add_positional_encoding.html
