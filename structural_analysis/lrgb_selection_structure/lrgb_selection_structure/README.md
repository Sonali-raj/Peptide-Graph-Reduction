# LRGB node-selection structural audit on GPU 1

Original + saved Random, Degree, PageRank, k-core and Betweenness-selected
TRAINING graphs. One combined table with all 14 requested properties.
No graph selection/coarsening/condensation, model training or ProtT5 inference.

## Saved paths recovered from the original selection/evaluation source

Project:
/home/sonali/my_conda_project/Application/Condensation/lrgb_node_selection

Original files:
/home/sonali/my_conda_project/Application/Coarsening/data/graphs_Fold1/Fold1_XXXXXX.pt

Saved selected files:
PROJECT/runs/selection_r0p5_fold1/METHOD/Fold1_XXXXXX.pt
METHOD = random, degree, pagerank, kcore, betweenness.

This adapter was built after inspecting run_selection.py,
train_selection_models.py and original_reference.py from the earlier LRGB
selection packages. Unlike CAMP, these are individual .pt graph files and
raw LRGB files may lack sequence and bond attributes. Retained original IDs
come from selected_original_nodes; no removed atom is mapped to another atom.

## Put this ZIP and run

Place lrgb_selection_structure.zip in:
/home/sonali/my_conda_project/Application/Coarsening/

```bash
cd /home/sonali/my_conda_project/Application/Coarsening
conda activate prott5-gine
unzip -o lrgb_selection_structure.zip
python -m pip install -r lrgb_selection_structure/requirements.txt
python lrgb_selection_structure/test_toy.py

# Physical GPU 1 (the second GPU) is visible as cuda:0 inside this process.
CUDA_VISIBLE_DEVICES=1 python lrgb_selection_structure/run.py \
  --device cuda:0 --preflight-only

CUDA_VISIBLE_DEVICES=1 python -u lrgb_selection_structure/run.py \
  --device cuda:0 --limit 2 --out runs/lrgb_selection_structure_smoke

CUDA_VISIBLE_DEVICES=1 nohup python -u lrgb_selection_structure/run.py \
  --device cuda:0 --out runs/lrgb_selection_structure_full \
  > lrgb_selection_structure_full.log 2>&1 < /dev/null &
tail -F lrgb_selection_structure_full.log
```

If you want a different physical GPU, change CUDA_VISIBLE_DEVICES to 2 or 3
and leave --device cuda:0. Check the GPU is available before launching.
For CPU-only processing explicitly use --device cpu. There is no silent CUDA
to CPU fallback. One process owns the chosen GPU; no multi-worker GPU spawning.
GPU accelerates double-precision eigenvalue computations and exact RWSE sparse
matrix products. Loading, shortest paths, Spearman, distribution comparisons
and reporting remain on CPU. GPU speedup is not guaranteed for small graphs.

Preflight performs a real CUDA eigensolver + sparse-RWSE test against the CPU
reference on the chosen GPU. Then the two-ID smoke exercises real graph files.
The complete CUDA path was not executable in the code-generation environment.

## Finding moved files / different result directories

```bash
python lrgb_selection_structure/run.py --discover-only
```

Override recorded locations explicitly as necessary:

```bash
CUDA_VISIBLE_DEVICES=1 python lrgb_selection_structure/run.py \
  --project /ACTUAL/lrgb_node_selection \
  --data-dir /ACTUAL/data \
  --selection-dir /ACTUAL/runs/selection_r0p5_fold1 \
  --metadata-dir /ACTUAL/data/lrgb_sequence_metadata \
  --results-root /ACTUAL/lrgb_node_selection/runs \
  --device cuda:0 --preflight-only
```

Use the same overrides in smoke/full commands. Discovery prints locations of
train_selection_models.py; it never guesses an arbitrary reduced dataset.
Metadata files required (read-only, never downloaded): peptides_func.csv,
lrgb_splits_peptides_func.json, lrgb_splits_peptides_func_valid_seqs.json.

Prediction results can be spread over several evaluator runs inside
results-root. The code matches the user's 20 Peptides-func node-selection
mAP entries (e.g. Random GCN .3417 and ProtT5+GINE .6398), the exact metadata
digest, full filtered train count, original validation/test policy and recorded
original/selection paths. Smoke results are rejected. Missing matches stop
before computation. --allow-different-results explicitly permits another
saved dataset/run with the mismatch recorded; omit it for this paper table.

## Exact training membership

Reproduces original_reference.load_records without importing training/PyG/
transformers or downloading metadata. Uses published valid-sequence IDs,
uppercase standard 20 amino acids and the original split/local-index order.
Only filtered Fold1 IDs are audited, just as the prediction evaluator used.
There may be more saved files on disk than valid training samples; those extra
files are not mixed into the results. The filtered count is printed rather
than hardcoded. Fold2/Test metadata enter only the training metadata digest;
no validation/test graph .pt files enter structural calculations.

All required original + five selected files must exist. Preflight validates
first three pairs per method; every graph is fully checked during its audit:
labels match metadata, hash matches when saved, method/retained IDs/50% ceiling
count agree, atom features are copied exactly, edge list is the exact induced
subgraph in original order. Saved bond fields are checked when both versions
contain them. Raw bond recovery is not performed because none of these
structural diagnostics depends on chemical bond categories. Missing raw bond
attributes are not replaced with invented bond features.

Current graph bytes are hashed; changes invalidate resume. Earlier neural
results did not record a historical SHA-256 of every selection file. Matching
result metadata/paths and current graph alignment are not a cryptographic
proof that graph bytes never changed after training. This is explicitly logged.
Keep input files stable while the audit runs.

## Combined 14-property table

Output: runs/lrgb_selection_structure_full/comparison_table.csv
Columns: Original, random, degree, pagerank, kcore, betweenness.
Rows:

1. Nodes retained (%)
2. Edges retained (%)
3. Mean degree
4. Mean cycle rank
5. Degree-distribution TVD
6. Mean-scaled degree Wasserstein distance
7. Mapped-distance Spearman
8. Normalized-Laplacian spectrum Wasserstein distance
9. RWSE MAE at step 20
10. Common-count REE
11. Matched top-100 REE
12. Hyperbolic error
13. Relative reconstruction error
14. Feature-energy epsilon

comparison_means.csv is the same table with numerical means. summary.csv
includes mean, population SD, median, valid counts and coverage for all
scalars; per_graph.csv contains per-ID diagnostics. manifest.json records
sources/settings/status and records/*.json enables resume and stores top
combinatorial eigenvalues. For analysis, share comparison_means.csv,
summary.csv and manifest.json after the FULL completion message.

Add --resume to the identical full command after interruption. Smoke and full
need separate output directories. Switching --device/backend/settings requires
new output because the provenance signature changes.

## Definitions / scope

Laplacian graph view: simple, undirected, unit-weight, self-loops removed;
isolates retained. Edge counts are undirected simple edges. Retention ratios
are TOTAL selected/original counts, while errors/descriptors average graphs
equally. SD measures graph-to-graph variation, not seed uncertainty.

Cycle rank = E-N+C, graph-theoretic cycle-space dimension, not chemical-ring
count or higher-dimensional homology. TVD compares full integer degree
histograms; mean-scaled W1 compares degree/mean(degree), with all-zero vectors
remaining zero. Normalized-Laplacian W1 compares FULL empirical spectra.
There is no 512-node cutoff, on either CPU or GPU.

Common REE compares largest algebraic combinatorial-Laplacian eigenvalues,
with m=min(100,N_original,K_random,...,K_betweenness) for EACH graph ID.
Matched top-100 uses exactly 100 eigenvalues on the SAME eligible graph IDs
across all five methods. Smaller graphs are not padded or mislabeled top-100.
Zero original eigenvalue denominators make REE undefined, not zero.

Node selection is not clustering. With R[j,retained_original_id[j]]=1,
X_selected=R X and L_lift=R.T L_selected R. Removed atoms get zero lift rows/
columns; they are NOT reassigned to retained atoms. X concatenates one-hot
codes for each categorical atom feature field (training-only shared vocab).
No numeric atom-category averaging, learned embeddings or ProtT5 features are
used as diagnostic signals.

E=trace(X.T L X), Es=trace(X_selected.T L_selected X_selected).
HE=arccosh(1+||(L-L_lift)X||_F^2 ||X||_F^2 /
[2 trace(X.T L X) trace(X.T L_lift X)]).
Relative RE=||L-L_lift||_F^2/||L||_F^2.
Feature epsilon=|sqrt(Es/E)-1|. This is for the chosen X, not every possible
signal. Zero energy denominators are explicitly undefined; no imputed zeros.

Distance and RWSE comparisons align ONLY retained original atom IDs. By
default ALL retained-node pairs enter distance evaluation; Spearman uses pairs
reachable in BOTH graphs, with lost reachability reported separately. Constant
or insufficient distances give undefined correlation. Optional
--distance-pairs 128 switches to explicitly recorded deterministic sampling.

RWSE is exact diag(T^t), t=1,2,4,8,16,20, via bounded column blocks. T uses
saved directed UNIT edges INCLUDING saved self loops, unlike the loop-free
Laplacian view. Duplicate directed entries fail visibly. Step-20 MAE appears
in the comparison table; all steps are in the detailed summaries. Double
precision CPU/CUDA results may differ slightly due to numerical arithmetic.

Full eigenvalues use quadratic matrix memory / roughly cubic arithmetic;
CUDA uses dense eigensolvers for both spectra. Distance work can also be
expensive on larger graphs. GPU OOM/numerical failures stop visibly and leave
completed records for resume, rather than silently skipping graphs.

Lifted-operator equation reference: Kumar, Sharma & Kumar (2023), A Unified
Framework for Optimization-Based Graph Coarsening,
https://jmlr.org/papers/v24/22-1085.html, equations (4)-(9). The selector lift
is an explicitly stated node-selection adaptation, not an FGC implementation.
