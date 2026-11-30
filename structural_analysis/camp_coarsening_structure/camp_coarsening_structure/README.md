# CAMP coarsening: one combined table of 14 structural properties

THIS is the coarsening audit for the user's CAMP Table 2. It is separate from
camp_selection_structure (node selection) and from the LRGB structural audits.
Uses Original + SCAL-VN, NOPE, GB-CGNN, GW-KGC training graphs. No UGC appears
in the supplied CAMP experiment. No coarsening, graph generation, neural
training, ProtT5, or validation/test graph reduction is run by this package.

## Verified training-code paths

Inspected the earlier train_camp_all_models.py, train_camp_coarse_original_val.py
and run_amp_batch.py source, including the actual cache loader and featurizer.
Default workstation benchmark:

/home/sonali/my_conda_project/Application/Coarsening/molecular_benchmark

Original training graph list:
BENCHMARK/runs/amp_two_dataset_methods/input/CAMP/train.pt

Coarsened training lists (same priority as training):
BENCHMARK/runs/amp_two_dataset_methods/METHOD/CAMP/train_checkpoint.pt
where METHOD is scal_vn, nope, gb_cgnn or gw_kgc.
If train_checkpoint.pt is absent, load ONLY the ['train'] entry of
METHOD/CAMP/coarsened_train_val.pt. Existing coarsened validation graphs in
that fallback file are ignored. All structural metrics use TRAINING only.

CAMP coarse records contain saved assignments and edge_index; NOPE records
need not contain node_feats. This adapter infers K from the membership array.
It does NOT mistake these for the LRGB prepared cache format. Empty feature
columns used internally only carry node count; all feature-energy diagnostics
use the ORIGINAL atom one-hot features averaged through saved memberships.

The CAMP builder uses target_policy='exact' for GB-CGNN at requested ratio 0.5.
LRGB GB-CGNN's 7.60% retention must not be copied into CAMP. Actual retention
is measured, not assumed. Default REE includes ALL FOUR CAMP methods. If you
explicitly want to exclude GB-CGNN from REE only, append
`--ree-methods scal_vn nope gw_kgc` to preflight/smoke/full commands. Its other
properties remain included. The REE method set is saved in the audit manifest.

## Install and run

Put camp_coarsening_structure.zip in:
/home/sonali/my_conda_project/Application/Coarsening/

```bash
cd /home/sonali/my_conda_project/Application/Coarsening
conda activate prott5-gine
unzip -o camp_coarsening_structure.zip
python -m pip install -r camp_coarsening_structure/requirements.txt
python camp_coarsening_structure/test_toy.py

# Prints exact ORIGINAL/coarsened file paths and validates identities/edges.
python camp_coarsening_structure/run.py --preflight-only

# Two actual CAMP training graphs, all four coarse representations.
python -u camp_coarsening_structure/run.py \
  --limit 2 --workers 1 --out runs/camp_coarsening_structure_smoke

# All 1600 training graph IDs.
nohup python -u camp_coarsening_structure/run.py \
  --workers 2 --out runs/camp_coarsening_structure_full \
  > camp_coarsening_structure_full.log 2>&1 < /dev/null &
tail -F camp_coarsening_structure_full.log
```

If you moved the benchmark, run:
`python camp_coarsening_structure/run.py --discover-only`
Then use `--benchmark /actual/molecular_benchmark` in each command. You can
supply `--roots /parent/to/search` for discovery or `--cache-root /actual/cache`
for the saved amp_two_dataset_methods folder. Ambiguous runs are not chosen
silently. No coarsening is ever invoked when caches are missing.

Default benchmark identification checks ALL 16 coarsened prediction rows in
the supplied CAMP table against saved result.json files. GCN/GAT/ProtT5+GINE
results are read from runs/amp_camp_all_models/METHOD/CAMP/MODEL/result.json.
For GINE, also checks runs/amp_camp_original_val/METHOD/CAMP/result.json and
runs/amp_gw_camp_original_val/METHOD/CAMP/result.json. A missing/mismatching
row stops the audit. `--allow-different-results` explicitly permits another
run and logs its mismatch; omit it for this paper table. Original neural
baseline numbers are NOT used to identify coarse caches or altered by this
script. This is a dataset structural audit, not re-evaluation of models.

Interrupted full run: add --resume to the SAME command. A subset output cannot
be resumed as a full run: use the separate smoke/full folders as above.

## Output: both previous property lists merged, with both new REE columns

runs/camp_coarsening_structure_full/comparison_table.csv

One table: columns Original, SCAL-VN, NOPE, GB-CGNN, GW-KGC; 14 property rows:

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

comparison_table.csv includes mean +/- population SD and valid counts for
graph-wise quantities. comparison_means.csv is the same combined table with
numeric means for manuscript formatting. summary.csv has every scalar and
its valid counts/coverage, per_graph.csv has per-ID results, manifest.json
records inputs/settings/status, records/*.json enables resume and saves top
combinatorial eigenvalues. Share comparison_means.csv, summary.csv and
manifest.json after the full audit to obtain a formatted, interpreted table.

No LRGB numerical results are reused. Actual CAMP values are calculated on
the workstation after the saved-input preflight succeeds.

## Exact metric conventions

- Laplacian structural view: simple undirected unit-weight graph, self-loops
  excluded, reciprocal and parallel edge entries merged; isolates retained.
  Node/edge retention = ratios of TOTAL training node/edge counts. Other
  summaries weight each graph equally. Edges mean simple undirected edges,
  not the number of stored directed bond entries.
- Mean degree includes isolates; cycle rank=E-N+C is the graph cycle-space
  dimension, not a chemical ring count or higher-dimensional homology.
- TVD=.5*sum_d |p_f(d)-p_c(d)| on full common integer degree support.
- Mean-scaled degree W1 compares d_f/mean(d_f) and d_c/mean(d_c); an all-zero
  degree vector remains zero. Coarse vertices are weighted equally here.
- Mapped distances: ALL unordered ORIGINAL atom pairs. For pair (u,v), compare
  fine shortest-path distance to coarse distance (a[u],a[v]); same-cluster
  coarse distance 0 is retained. Spearman uses pairs reachable in both views.
  Lost reachability and original-unreachable counts are separately saved.
  Constant or insufficient paired distances give undefined correlation.
  Full shortest-path matrices and pairwise arrays can use quadratic memory;
  workers are bounded (default 2). No distances are sampled by default.
- Normalized spectrum: full eigenvalue distributions of symmetric normalized
  Laplacians, compared by 1-Wasserstein distance. Full spectra for EVERY graph,
  no 512-node limit. Largest combinatorial eigenvalues are computed separately.
- RWSE: exact diag(T^t) with saved directed UNIT edges INCLUDING saved loops;
  t=1,2,4,8,16,20. Compare fine RWSE at every atom to coarse RWSE at its
  assigned supernode, then MAE across original atoms. Different from the
  loop-free Laplacian convention. Duplicate directed edges fail explicitly.
- REE_common: largest algebraic COMBINATORIAL Laplacian eigenvalues descending;
  m_g=min(100,N_g,K_g for each included REE method), common across included
  methods for EACH original graph ID. Different graphs may have different m.
- REE_top100_matched: exactly 100 largest eigenvalues, SAME eligible original
  graph IDs across all included REE methods. All other graph IDs are explicitly
  ineligible for this metric, rather than padded or mislabelled top-100.
  Relative errors with a zero original eigenvalue denominator are undefined.
- Membership C is N x K, hard 0/1 with one entry per original atom;
  M=diag(cluster masses), P=M^{-1} C.T. X is concatenated one-hot features for
  each original categorical atom field, vocabularies shared from training only.
  Xc=P X; Llift=P.T Lc P. No residue-level ProtT5 or trained AtomEncoder features
  are claimed. Bond feature vectors are not scalar adjacency weights.
- HE=arccosh(1+||(L-Llift)X||_F^2 ||X||_F^2 /
  [2 trace(X.T L X) trace(X.T Llift X)]).
- Relative RE=||L-Llift||_F^2 / ||L||_F^2, normalized squared Frobenius error.
- E=trace(X.T L X), Ec=trace(Xc.T Lc Xc), epsilon=|sqrt(Ec/E)-1|.
  Epsilon is specific to this diagnostic feature matrix, not an all-signal
  theorem. Absolute low coarse energy alone need not mean preservation.
- Numerically undefined metrics remain blank with explicit valid coverage;
  never imputed as zero. Original self-comparison errors are not applicable.
  SD is variation across graphs, not variability across training seeds.

Reference for REE/HE/lift/RE/feature-energy equations:
Kumar, Sharma & Kumar (2023), A Unified Framework for Optimization-Based
Graph Coarsening, https://jmlr.org/papers/v24/22-1085.html, equations (4)-(9).
This is an evaluation adapter, not an FGC algorithm implementation.

## Provenance and computation limits

Validates graph hashes, labels when saved, assignment lengths/coverage,
nonempty clusters, bounds, and that EVERY coarse edge has an underlying
original molecular bond (same condition checked by the inspected training
featurizer). Checks actual saved caches rather than recreating partitions.
SHA-256s of current graph/result files are recorded and checked on resume;
source hashes are checked again at completion to reject changes during audit.

The earlier CAMP training result JSONs do not store historical SHA-256s of
all graph cache bytes. Current matching graph identities/result fingerprints
and input checks are not a cryptographic proof of unchanged files since
training. This limitation is explicitly recorded; no such guarantee is claimed.

CPU only; reuse Torch in prott5-gine, do not replace CUDA Torch. Full normalized
spectra use dense eigensolvers (quadratic matrix memory, roughly cubic work).
Top-100 uses sparse ARPACK on larger graphs with retry, and fails visibly on
nonconvergence. Exact RWSE uses bounded column blocks. No runtime promise.
