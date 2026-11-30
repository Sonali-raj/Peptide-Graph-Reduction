# Disjoint-union diagnostics: exact definitions

## Scope and source verification

This is an additional analysis of the existing **custom four-method
condensation suites**. The original dataset is a disjoint union of all
original training peptide graphs, not a single connected molecular graph.
The reduced dataset is a verified subset of whole source graphs. Every
retained graph must have the same ordered base categorical atom features,
node count and saved directed edge set as its source. The code fails if
this is false; it never fabricates an atom-to-synthetic-node mapping.

The selected graphs may have learned x_cont, soft labels and ProtT5
embeddings. The structural diagnostics below measure **topology and
original categorical diagnostic signals**, not those learned model inputs.
This supplied implementation is not assumed to reproduce every named
method's published algorithm without adaptation.

No graph reduction or training is repeated. New folders and output paths
leave previous results intact. Actual `.pt` loading and CUDA execution
still require workstation preflight/smoke verification. Local tests use
NumPy/SciPy fixtures and compare against explicit small union matrices.

## Conventions

- G is the disjoint union of all original training graphs; Gs is the
  disjoint union of the selected whole source blocks.
- A is the simple, undirected, loop-free, unit-weight adjacency for
  degree, Laplacian, distance and cycle-rank metrics.
- L = D - A is the combinatorial Laplacian. Normalized Laplacians use
  SciPy's isolated-node convention (isolated diagonal = 0).
- R selects retained vertices in their known original node order.
- Ls = R L R.T because selection removes complete disconnected blocks.
- Lhat = R.T Ls R: it equals L on retained blocks and is zero on deleted
  vertices. This is a reconstruction/deletion convention, not a claim
  that synthetic missing nodes were recovered.
- The full union is never materialized as a dense million-node matrix.
  Block-diagonal identities give exact scalar results up to floating-point
  precision. Native full spectra are computed separately for each peptide.

## REE

The eigenvalue multiset of a block-diagonal union equals the union of its
block eigenvalue multisets. Eigenvalues are combinatorial-Laplacian
eigenvalues in descending order. The program computes each block's full
eigenvalues on CPU, retains its largest min(100,n) values, concatenates
them, and selects the global largest 100. This is sufficient to recover
the exact global largest 100, including multiplicities.

Common count m = min(100, N_original, N_DosCond, N_KiDD, N_MIRAGE, N_SGDC).

REE = mean_i |lambda_i(G) - lambda_i(Gs)| / lambda_i(G), i=1..m.

Matched top-100 uses exactly 100 only when all unions have at least 100
vertices and original denominators are positive. In these full datasets,
both versions normally use 100 and therefore coincide. There is **one
union comparison per method**, not a mean over paired peptide graphs.
Top-100 global REE emphasizes the largest eigenvalues, which can be
dominated by a limited number of peptide blocks. It is not directly the
previous mean per-peptide REE.

## Relative reconstruction error

RE = ||L - Lhat||_F^2 / ||L||_F^2.

Since complete blocks are removed, the numerator is exactly the sum of
||Lg||_F^2 over omitted graphs; the denominator sums it over all originals.
For a simple undirected graph, ||Lg||_F^2 = sum_i degree_i^2 + 2*E_g.
This incorporates deleted vertices; it does not silently compare only
retained blocks (which would yield zero).

## Categorical-signal energy epsilon and hyperbolic error

X is a global field-wise one-hot encoding of the original nine categorical
atom fields. Each row has nine ones. Categories are separate for each
field; integer category codes are never treated as ordinal measurements.
Xs = R X. X does not include learned x_cont, learned labels, ProtT5 or
synthetic continuous features.

E = tr(X.T L X), Es = tr(Xs.T Ls Xs).

epsilon = |sqrt(Es/E) - 1| for E>0.

HE = acosh(1 + ||(L - Lhat) X||_F^2 * ||X||_F^2 / (2*E*Es)).

E, Es, ||X||_F^2 and the squared operator-signal difference are accumulated
exactly blockwise. The difference term contains only removed blocks.
Block-local subsets of one-hot feature columns give the same scalar
sums as a shared global categorical feature space. HE is undefined when
E or Es is zero; relative RE is undefined for a zero-norm original L.
For E=Es=0 epsilon is zero under the documented chosen-signal convention.

These are chosen-signal diagnostics, not guarantees for all possible
signals and not preservation of the learned condensation features.

## RWSE MAE

P uses the **saved directed unit edges including saved self-loops**,
normalized by outgoing degree. Dead rows are zero. Duplicate saved edges
fail rather than silently changing the random-walk convention.

r_i = (P^20)_ii. Original node identities align retained RWSE exactly.
On a deleted vertex, reconstructed rhat_i is defined as zero: its lifted
graph vertex has a zero transition row. This uses the same dead-row
convention rather than adding an absorbing self-loop.

Full-union MAE = (1/N_original) sum_i |r_i - rhat_i|.

For whole-block deletion this equals the omitted blocks' sum of original
RWSE divided by N_original. Retained-node-only MAE is exactly zero after
verification; it is included as a sanity check, not a preservation claim.

RWSE is calculated exactly by propagating blocks of identity columns.
CPU SciPy sparse operations or CUDA float64 sparse multiplication are
available. No sampled approximation or graph-size cutoff is used.

## Mapped-distance Spearman and mandatory coverage

Use unordered, distinct node pairs (i<j). All pairs across different
original components already have infinite distance. Removing a whole
graph makes its formerly finite within-component pairs unavailable in
the reconstructed graph. Infinity is never arbitrarily replaced by zero
or a finite cap to obtain a correlation.

Spearman is evaluated on original pairs whose reconstructed endpoints
remain retained and whose distances are finite in both graphs. On this
verified whole-block subset, those distances are unchanged exactly, so
Spearman = 1 if the evaluated distances have at least two distinct values;
otherwise it is genuinely undefined (constant or insufficient pairs).

The program computes this result analytically after topology verification,
without allocating giant all-pairs distance matrices. For a simple graph,
finite non-self distances have values above one iff the number of finite
unordered pairs exceeds the number of edges. This is an exact test for
the needed distance variation.

Original finite-pair count = sum_components size*(size-1)/2.
Evaluated finite-pair count = the same sum over retained components.
Coverage = evaluated / original finite-pair count.

**A correlation of 1 with 50% coverage is not perfect full-dataset
preservation.** The table always includes both pair counts and coverage.

## Other union metrics

Node/edge retention uses global totals. Total components and total cycle
rank describe the disjoint union. Mean degree of the union = 2*total E /
total N; a separately labeled mean degree per peptide is also reported.
Mean cycle rank per peptide is total cycle rank / number of retained graphs.

Degree TVD uses the union's node-weighted degree histogram. Mean-scaled
degree Wasserstein uses degrees divided by each union's own mean degree.
An edgeless union contributes zero scaled degrees explicitly. Normalized
spectrum Wasserstein compares all eigenvalues of each **native union**,
before reconstruction zero-padding; one eigenvalue carries equal mass.

These node/eigenvalue-weighted union metrics differ from the preceding
equal-graph corpus-mixture distances and paired per-peptide metrics. Keep
their labels and definitions in any paper table.

## Outputs and restarting

- comparison_table.csv: Original + four methods, all metrics and coverage.
- results.json: unrounded values; null only for mathematically undefined cases.
- undefined_metrics.json: fields undefined under the explicit conventions.
- provenance_report.json: source indices and verified topology/base signals.
- manifest.json and records/: completion, input hashes and resumable block metrics.

For a failure, use the same command/output with --resume. Input, source
selection, device, smoke flag and code hashes must remain unchanged.
Use a new output after code changes or when moving from --smoke to full.

Smoke mode verifies the complete real experiment but computes only a small
set of source blocks containing retained and deleted examples for every
method. Smoke percentages/REE are not full-run results; top-100 may be
undefined for tiny smoke unions. Full runs have no sampling cutoff.
