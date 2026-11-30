# CAMP node-selection structural comparison: 14 requested properties

Read-only audit of Original, Random, Degree, PageRank, k-core and Betweenness
TRAINING graphs at 50% requested node retention. Uses the saved datasets from
`camp_node_selection.zip` / `run_camp_selection.py`, not regenerated selections.
Does not train models, run ProtT5, change graph caches, or reduce validation/test.

## Where to put the ZIP

`/home/sonali/my_conda_project/Application/Coarsening/`

```bash
cd /home/sonali/my_conda_project/Application/Coarsening
unzip -o camp_selection_structure_gpu.zip
conda activate prott5-gine
python -m pip install -r camp_selection_structure_gpu/requirements.txt
python camp_selection_structure_gpu/test_toy.py

# Locate saved runs and identify the one behind the supplied prediction table.
python camp_selection_structure_gpu/run.py --discover-only

# Automatically proceeds only if exactly one run matches all 20 table rows.
python camp_selection_structure_gpu/run.py --preflight-only

# Verify two real training graphs, each with all five saved selected versions.
python -u camp_selection_structure_gpu/run.py \
  --limit 2 --workers 1 --out runs/camp_selection_structure_gpu_smoke

# All 1600 original training graphs and all five selection methods.
nohup python -u camp_selection_structure_gpu/run.py \
  --workers 2 --out runs/camp_selection_structure_gpu_full \
  > camp_selection_structure_gpu_full.log 2>&1 < /dev/null &
tail -F camp_selection_structure_gpu_full.log
```

If discovery lists multiple matching copies, choose the actual training run:

```bash
python camp_selection_structure_gpu/run.py \
  --run /ABSOLUTE/PATH/TO/runs/camp_selection_r0p5_p50 --preflight-only
```

Use the SAME `--run` in smoke/full commands when choosing explicitly.
`--run` must be the parent of `prepared/` and `results/`, not either subfolder.
Discovery searches Application and /home/sonali/coarsening_application with a
bounded depth and exclusions for large data/repository directories. For a run
elsewhere, pass `--roots /parent/to/search` or an explicit `--run`.
If no table-matching run is found, do not regenerate graphs to make this audit
work. Inspect the discovered paths. Legacy `amp_node_selection/CAMP/*_r0.5_s42.pt`
without this package's prepared manifest/results layout is not guessed or
silently substituted. Send the discovery output if your actual run uses that
older layout. `--allow-different-results` explicitly audits another supported
run and records the table mismatch; omit it for the supplied table.

Interrupted runs: add `--resume` to the SAME full command. Existing completed
records are reused only with identical inputs/settings/version signatures.
Use a fresh output directory after changing settings. Source file SHA-256s
are recorded and checked on resumed invocations. Keep source files unchanged
while the audit runs.

## Saved-source validation

Expected files:

- RUN/prepared/manifest.json with source, digest, ratio, seed, methods, counts.
- RUN/prepared/{random,degree,pagerank,kcore,betweenness}_train.pt.
- RUN/results/METHOD/{gcn,gat,gine,prott5_gine}/results.json.
- ORIGINAL_SOURCE/{train,val,test}.pt, as recorded in the prepared manifest.

Automatically compares test AP/AUROC/F1 against all 20 rows of the user's
four-decimal table. Verifies the original runner's full input checksum and
1600 training graph identities. Original validation/test are read ONLY to
reproduce the recorded input checksum, never used in structural metrics.
Every selected cache is validated against its original graph: matching graph
hash, sequence and label; unique retained original atom IDs; exactly copied
atom/bond features; exact induced directed edge list; ceil(0.5*N) nodes.

The earlier training package does not record a historical SHA-256 of each
selected cache at training time. This audit checks CURRENT saved selected
caches and logs their hashes; it cannot prove they were never changed after
training. Prediction-score fingerprints establish run identification, not a
cryptographic link from neural checkpoints to all cache bytes. This limitation
is explicitly recorded in the audit manifest.

## The 14 reported properties

1. Nodes retained (%): ratio of summed selected/original training node counts.
2. Edges retained (%): ratio of summed simple undirected edge counts.
3. Mean degree: graph-wise average degree, then mean across graphs.
4. Mean cycle rank: E-N+C for each graph; graph-theoretic cycle-space dimension,
   not a chemical-ring count or higher-dimensional homology calculation.
5. Degree-distribution TVD: 0.5*sum_d |p_original(d)-p_selected(d)|, on full common
   integer degree support, including zero-degree vertices.
6. Mean-scaled degree Wasserstein: W1(d_original/mean(d_original),
   d_selected/mean(d_selected)); an all-zero degree vector remains zero.
7. Mapped-distance Spearman: same retained atom pairs compared in both graphs.
   Default: ALL retained-node pairs for EVERY graph. Only pairs reachable
   in BOTH graphs enter the correlation. Lost reachability and fine-unreachable
   pairs are counted separately; constant/insufficient distances are undefined.
   Optionally use `--distance-pairs 128` for explicitly sampled distances; this is
   recorded in the manifest and coverage fields. Default is 0 = all pairs.
8. Normalized-Laplacian spectrum Wasserstein: full empirical eigenvalue
   distributions of symmetric normalized, simple unit-weight Laplacians.
9. RWSE error: MAE at step 20 by default in comparison_table.csv. Additional
   steps 1,2,4,8,16 are in summary/per_graph CSVs. Compare diag(T^t) for retained
   original IDs with the corresponding selected nodes. EXACT block matrix
   powers, not stochastic walks. T uses saved directed unit edges including
   saved self loops; duplicate directed entries cause an explicit error.
10. REE common count: largest algebraic COMBINATORIAL Laplacian eigenvalues,
    descending, m=min(100,N_original,K_random,...,K_betweenness) for EACH graph
    ID. Equal counts across all five methods within each graph. Also outputs
    REE_top100_matched on the SAME subset with >=100 nodes in every view.
11. Matched top-100 REE: exactly 100 eigenvalues on the SAME eligible graph
    IDs for all five methods; valid counts are reported, with no size cutoff
    for the other metrics.
12. Hyperbolic error: see definitions below.
13. Relative reconstruction error: see definitions below.
14. Feature-energy epsilon: see definitions below.

All per-graph errors are averaged with equal graph weights. Standard deviation
is population variation across graphs, not variation across training seeds.
Undefined values are blank, with explicit valid_graphs/coverage; never zero.
Original self-comparison errors are marked not applicable rather than invented.

## Node selection requires a different mapping from coarsening

Let R be K x N, R[j, selected_original_nodes[j]]=1, all other entries zero.
There is NO assignment of removed atoms to retained atoms. Therefore R R.T=I,
X_selected=R X, and L_lift=R.T L_selected R. The lift has zero rows/columns at
removed original nodes. These metrics are an explicit node-selection adaptation
of the lifted-operator equations, not the cluster-averaging lift in coarsening.

X concatenates one-hot categories for each original atom-feature column.
Category vocabularies come from the original training set only. No numeric
atom-category IDs are averaged; no learned embeddings or ProtT5 features are
used in these controlled feature-signal diagnostics.

- E=trace(X.T L X), E_selected=trace(X_selected.T L_selected X_selected).
- HE=arccosh(1+||(L-L_lift)X||_F^2 ||X||_F^2 /
  [2 trace(X.T L X) trace(X.T L_lift X)]).
- Relative RE=||L-L_lift||_F^2 / ||L||_F^2.
- epsilon=|sqrt(E_selected/E)-1|, for E>0. Both energies zero gives 0;
  a zero original and positive selected energy gives undefined.

An edgeless selected graph has zero selected DE; HE is undefined when its
energy denominator is zero. A low absolute selected DE does not by itself
mean preservation; smoothing, deletion and collapse can lower energy.
Epsilon applies to this chosen feature matrix, not every possible graph signal.

Laplacian metrics remove self-loops, merge reciprocal/parallel edge entries and
use unit weights, exactly as declared above. Bond-category vectors are NOT
scalar adjacency weights. RWSE intentionally follows a different saved-edge
convention. Distances/RWSE are aligned only on retained atoms; reconstruction
metrics evaluate the entire zero-padded lift. Do not confuse the two scopes.

Reference for lifted-operator metric equations: Kumar, Sharma and Kumar (2023),
A Unified Framework for Optimization-Based Graph Coarsening,
https://jmlr.org/papers/v24/22-1085.html, equations (4)-(9).

## Computation and outputs

CPU mode or optional CUDA acceleration. No 512-node cutoff: full normalized spectra and RWSE are computed on
every original/selected graph. Dense spectral solvers may be slow on large
molecules (O(N^2) matrix memory, roughly O(N^3) work); one worker is the default; CPU mode supports --workers 2. Large top-eigenvalue calculations use sparse ARPACK with a retry;
non-convergence fails visibly, preserving completed records for resume.

`runs/camp_selection_structure_gpu_full/` contains:

- comparison_table.csv: the requested 14 rows x Original and five methods.
- summary.csv: mean, SD, median, valid counts and coverage for every scalar.
- per_graph.csv: all graph-wise results, including reachability diagnostics.
- manifest.json: source paths/checksums, table matches, settings and status.
- records/*.json: completed per-ID results for resume.

For analysis, share comparison_table.csv, summary.csv and manifest.json.

## GPU usage

Use physical GPU 2 for this separate audit (change the visible GPU if needed):

```bash
CUDA_VISIBLE_DEVICES=2 python camp_selection_structure_gpu/run.py --device cuda:0 --preflight-only
CUDA_VISIBLE_DEVICES=2 python -u camp_selection_structure_gpu/run.py --device cuda:0 --limit 2 --out runs/camp_selection_structure_gpu_smoke
CUDA_VISIBLE_DEVICES=2 nohup python -u camp_selection_structure_gpu/run.py --device cuda:0 --out runs/camp_selection_structure_gpu_full > camp_selection_structure_gpu_full.log 2>&1 < /dev/null &
tail -F camp_selection_structure_gpu_full.log
```

CUDA mode computes full double-precision combinatorial and normalized spectra
and exact sparse-block RWSE on one GPU. Distance, feature-energy and summary
operations remain on CPU. GPU mode requires --workers 1 (default). Preflight
tests the actual CUDA eigensolver and sparse matrix powers against a CPU
three-node reference before processing real graphs. GPU failure stops visibly;
there is no silent CPU fallback. Use --device cpu --workers 2 for CPU mode.
CUDA hardware performance has not been measured in the delivery environment.

comparison_means.csv provides the same 14 rows as plain numeric means;
comparison_table.csv includes means, SDs and valid counts. Nodes/edges retained
are aggregate count ratios; all other rows are equal-weight graph means.
Matched top-100 REE uses a restricted eligible subset; common-count REE
uses all IDs with valid denominators, with up to 100 eigenvalues per ID.
