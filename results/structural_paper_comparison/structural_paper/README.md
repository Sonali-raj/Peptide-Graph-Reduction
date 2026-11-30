# Structural comparison for the paper

Use the original saved experiments. The abandoned per-graph PG experiment is
excluded. This package performs no coarsening, condensation, training or GPU
computation. All numerical tables come from the supplied structural audits.

## Recommended paper presentation

1. In Experiments, add a subsection named **Structural Preservation** after
   the predictive-performance results.
2. Use the LRGB and CAMP paired tables to compare coarsening and selection.
   Main columns: achieved node retention, degree TVD, mean-scaled degree
   Wasserstein, normalized-spectrum Wasserstein, RWSE20 MAE and mapped-distance
   Spearman. Keep the two paradigms visibly grouped.
3. Present condensation in its own corpus-level table. Show retained graph
   count, node retention, node-weighted degree TVD, native-union spectrum
   Wasserstein, global top-100 REE and finite-distance-pair coverage.
4. If page space is limited, use the paired heatmap plus one combined
   condensation table in the main paper, and put the five full LaTeX tables
   and all supplied metrics in the supplement. Do not create an overall
   winner, pooled ranking, radar average or a combined error score.
5. Use SVG figures for editable vector output or PNG for preview. Plot values
   are raw recorded means. Shading is normalized separately per metric and
   panel. Colors have no significance-test interpretation.

## Files

- `paper_tables.tex`: two paired tables, two condensation tables and one
  supplementary union-lift table. Requires `booktabs`; use `\input{...}`.
- `discussion.tex`: an English analysis subsection to adapt to the paper.
- `supplement_14_properties.tex`: four complete per-graph property tables.
- `paired_14_properties.csv`: 322 cells with means, SD, valid counts and sources.
- `paired_summary.csv`: 19 method/dataset rows; means, SD and metric-specific
  valid graph counts. SD is variation over graphs, not variation over runs.
- `condensation_union_summary.csv`: eight union comparisons, one per method
  and dataset. These are single corpus statistics, with no invented SD.
- `all_supplied_metrics.csv`: long-form values from the supplied audit outputs.
  Original strings and missing/undefined values are preserved.
- `figures/`: two annotated figures, each in PNG and SVG formats.
- `source_tables/`: supplied CSVs and the extracted LRGB coarse audit.
- `source_manifest.json`: source identities, protocol mapping and checksums.
- `collect_structural_results.py`: optional workstation collector for existing
  reports. It does not recompute results or load graph tensors.
- `build_paper.py`: rebuilds numerical tables and figures from source_tables.

## Essential interpretation rules

**Different LRGB cohorts.** Coarsening/selection use 10,772 original training
graphs. The retained-corpus condensation audit uses 10,873. CAMP uses 1,600.
Do not write that every LRGB experiment used exactly the same source graphs.
Direct cross-paradigm conclusions on LRGB are descriptive and cohort qualified.

**Different achieved budgets.** LRGB GB-CGNN retains 7.5988% of original nodes,
not 50%. Show it as a separate-budget case. The other LRGB coarseners retain
roughly 50%, and all four CAMP coarseners retain roughly 50%.

**Different estimands.** A mean per-peptide distance, an equal-graph corpus
mixture distance and a node-weighted disjoint-union distance are distinct.
Do not directly rank their numbers or average them together. The final union
tables supersede the old N/A entries ONLY under their stated union definitions;
the earlier equal-graph mixture tables are retained as separate supplementary
sources, not overwritten with union values.

**Condensation topology.** The audited custom implementations retain whole
source molecular topology blocks. Structural analysis therefore measures
corpus selection/deletion, not per-molecule synthetic node reconstruction.
It uses original categorical atom signals, not learned continuous features,
labels or protein vectors. The method names identify the saved implementations;
this report does not establish faithful reproduction of the original papers.

**Perfect conditional metrics are not full preservation.** Condensation's
retained-node RWSE MAE is zero and retained-finite-pair distance correlation
is one by unchanged-block construction. Only about 50% of original finite
pairs are covered. Report coverage beside correlation. Likewise, selection's
high distance correlations concern evaluated mutually reachable pairs;
valid-graph counts do not supply pair coverage or prove connectivity retention.

**Names and definitions matter.** Union reconstruction uses squared Frobenius
relative error with zero padding. Union epsilon is a chosen categorical-signal
energy diagnostic. Global REE concerns the largest 100 union eigenvalues.
These must not be substituted for per-graph metrics with other definitions.
See `union_definitions.md` for exact formulas from the supplied audit code.

**No significance claims.** Means/SD come from graphs of one saved experiment.
No seed-level replication, paired statistical test or confidence interval is
available in the supplied aggregate tables. Do not say significantly better.
No correlation with AP/AUROC is calculated in this package: matching prediction
results and protocols would be needed for that analysis.

## Spectral source recovered and checked

The original `lrgb_spectral_results.zip` was located and its `summary.csv`
and manifest are now included. Its parent signature exactly matches the
broad LRGB coarse audit. The manifest records completion of 10,772 training
graphs and full training-file byte-digest verification. No new workstation
computation was performed to reproduce those digest checks here.

`paired_14_properties.csv` and `supplement_14_properties.tex` now provide
all 14 named per-graph properties for the four dataset/paradigm combinations,
including SD and valid counts in CSV. No pasted rounded value replaces an
available full-precision source value.

Three supplied-text issues are recorded rather than silently merged:

- The pasted CAMP coarsening section duplicates the LRGB five-method table.
  CAMP uses the original verified four-coarsener CSV with 1,600 graphs.
- The pasted four-method REE values (UGC 0.416025, SCAL 0.466673, NOPE
  0.459272, GW-KGC 0.467960) are not the five-method common-count REE values
  in this spectral summary. Their exact method set/eigenvalue count and
  source are unresolved here. They are excluded from the final tables.
- The original LRGB coarse top-100 values use 2,883 UGC graphs, 2,975 SCAL
  graphs, 2,931 NOPE/GW-KGC graphs and zero GB-CGNN graphs. Those means are
  explicitly labeled method-specific eligible graphs. No matched-top-100
  claim or winner is inferred. NOPE hyperbolic error has 10,771 valid graphs.

Five-method LRGB common-count REE uses a common count within each graph,
with mean count 11.5597. Do not compare this directly with selection's
common-count REE as if they used the same eigenvalue budget. Union REE
uses yet another protocol, namely the global largest 100 eigenvalues.

## Rebuild

```bash
python complete_supplement.py
```

Requires Python, NumPy, pandas and Matplotlib. It validates row counts,
finite values, whole-block invariants and the equal reported DosCond/KiDD
structural summaries. Rendering was inspected for clipped labels and values.
