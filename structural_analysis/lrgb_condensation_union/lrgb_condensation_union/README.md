# LRGB condensation: disjoint-union audit

Extract this folder under `/home/sonali/my_conda_project/Application/Coarsening`.
Use the existing `prott5-gine` environment. Do not upgrade the environment
or rerun condensation/training for this audit.

```bash
cd /home/sonali/my_conda_project/Application/Coarsening
conda activate prott5-gine
python lrgb_condensation_union/run.py --preflight-only

CUDA_VISIBLE_DEVICES=1 python -u lrgb_condensation_union/run.py \
  --device cuda:0 --smoke --out runs/lrgb_condensation_union_smoke

CUDA_VISIBLE_DEVICES=1 nohup python -u lrgb_condensation_union/run.py \
  --device cuda:0 --out runs/lrgb_condensation_union_full \
  > lrgb_condensation_union_full.log 2>&1 < /dev/null &

tail -F lrgb_condensation_union_full.log
```

Run full only after `SMOKE LRGB DISJOINT-UNION AUDIT COMPLETE`.
A smoke output is not a full training-dataset result. It checks genuine
retained and deleted source blocks across all four methods.

Result: `runs/lrgb_condensation_union_full/comparison_table.csv`.
For a failed full run, repeat its exact command/output with `--resume`.

Full spectra run on **CPU float64** using SciPy with a second solver retry.
RWSE uses **GPU 1** (logical `cuda:0`) when selected. CPU option:
`--device cpu`. No graph-size cutoff or approximate spectrum sampling.
No giant dense union matrix is allocated.

The audit reuses the existing saved original and condensed training graphs.
It verifies the same base categorical features and node-ordered topology
before using the exact whole-block deletion identities. Unknown or changed
mappings fail explicitly rather than producing fabricated preservation errors.
Previous audit packages, caches, graphs and output files are untouched.

Read **DEFINITIONS.md** for every formula and interpretation. In particular:

- Global-union REE compares the union's largest eigenvalues, not a mean of
  per-peptide REE. Both common-count and matched top-100 normally use 100
  eigenvalues on full datasets and therefore coincide.
- Reconstruction, epsilon, hyperbolic error and full-node RWSE MAE include
  deleted original blocks using an explicit zero-padded lift.
- Epsilon/hyperbolic error use the original nine-field categorical one-hot
  diagnostic signals. They do not measure learned x_cont or ProtT5 features.
- Distance Spearman is conditional on mutually finite retained node pairs;
  unchanged retained blocks give correlation 1. Finite-pair coverage is
  mandatory and reported alongside it. Removed infinite distances are not
  replaced with artificial finite distances.
- All-node RWSE MAE counts deleted vertices, while retained-only MAE is
  exactly zero. Both are clearly labeled.
- Genuine zero-denominator/constant-distance cases remain explicitly
  undefined in `undefined_metrics.json`. Numbers are never fabricated.
- Degree/spectrum distributions use node/eigenvalue weighting for a single
  union, not the earlier equal-graph corpus-mixture weighting.

Local verification (no Torch required for fixtures):

```bash
OPENBLAS_NUM_THREADS=1 python lrgb_condensation_union/test_union.py
OPENBLAS_NUM_THREADS=1 python lrgb_condensation_union/test_inputs.py
```

Tests compare blockwise REE, reconstruction, chosen-signal energy/hyperbolic
error, RWSE MAE, full normalized spectrum distance and distance coverage
against explicit small union matrices. Tests also check source identity,
changed-topology rejection, dataset input formats and resume. Actual .pt
loading and CUDA hardware are not available in the development environment;
preflight/smoke test those paths on the workstation.

Default suite:
`/home/sonali/my_conda_project/Application/Condensation/lrgb_condensation_suite`.
Originals:
`/home/sonali/my_conda_project/Application/Coarsening/data/graphs_Fold1`.
Each method's `runs/*/{method}_r0p5_s42/condensed_fold1.pt` is resolved by
matching its full 10,873-original-graph manifest and the 13 supplied
prediction rows (validation/test AUPRC and test AUROC). No sequence filter
is applied: this cohort differs from the 10,772-graph selection audit.
Overrides: `--suite-root /absolute/path`, `--data-dir /absolute/path`.
