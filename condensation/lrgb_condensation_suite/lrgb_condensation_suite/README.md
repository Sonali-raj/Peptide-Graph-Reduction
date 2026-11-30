# LRGB Peptides-func graph-condensation suite

This package runs four graph-level condensation methods on the established
LRGB Peptides-func protocol:

1. `doscond` — one-step gradient matching (KDD 2022).
2. `kidd` — kernel-ridge graph dataset distillation (KDD 2023).
3. `mirage` — model-agnostic computation-tree/WL-pattern distillation (ICLR 2024).
4. `sgdc` — self-supervised graph dataset condensation (KDD 2024).

Each method has one launcher.  It first builds a condensed **Fold1**, then
trains `GCN`, `GAT`, `GINE`, and frozen-`ProtT5+GINE` sequentially.  Checkpoint
selection uses **original Fold2** and final evaluation uses **original Test**.

## Important definition

`--ratio 0.5` means

```
total nodes in condensed Fold1 / total nodes in original Fold1 = 0.5
```

This is a total-node budget.  It is not `original/condensed = 0.5`, which would
make the condensed set larger.  Graph-dataset-condensation papers commonly
report graphs-per-class rather than this node ratio; the runner records both
the requested node ratio and achieved node ratio.

## Why this is an adaptation

The official papers do not contain an LRGB Peptides-func, multi-label, or
ProtT5 experiment.  Their original objectives are retained, but the following
domain adaptations are explicit and recorded in every `manifest.json`:

- multi-class losses become 10-label BCE objectives;
- the budget is total nodes rather than graphs-per-class;
- categorical atom/bond attributes are embedded before optimizing synthetic
  continuous features;
- a synthetic graph-level ProtT5 vector is learned/selected together with a
  synthetic graph, because a synthetic graph has no amino-acid sequence;
- original Fold2/Test are never condensed.

Thus, results should be described as **LRGB adaptations of** the methods, not
as paper-reproduced numbers.

## Install

Use the existing `prott5-gine` environment, then install missing packages:

```bash
pip install -r requirements.txt
```

Expected data layout (same as the earlier coarsening package):

```text
/home/sonali/my_conda_project/Application/Coarsening/data/
  graphs_Fold1/
  graphs_Fold2/
  graphs_Test/
  lrgb_sequence_metadata/
```

The loader accepts `.pt` graphs stored as PyG `Data` objects or dictionaries.
It checks counts, labels, and local/global identifiers before training.

## One command per method

From this directory:

```bash
CUDA_VISIBLE_DEVICES=0 bash commands/run_doscond.sh
CUDA_VISIBLE_DEVICES=0 bash commands/run_kidd.sh
CUDA_VISIBLE_DEVICES=0 bash commands/run_mirage.sh
CUDA_VISIBLE_DEVICES=0 bash commands/run_sgdc.sh
```

Each command automatically runs all four downstream models in this order:

```text
GCN -> GAT -> GINE -> Frozen ProtT5+GINE
```

To use another GPU, change only `CUDA_VISIBLE_DEVICES`. To test wiring quickly:

```bash
CUDA_VISIBLE_DEVICES=0 bash commands/run_doscond.sh --smoke-test
```

## Outputs

For method `doscond`, outputs are written under:

```text
runs/condensation/doscond_r0p5_s42/
  condensed_fold1.pt
  manifest.json
  condensation_history.json
  GCN/{best_model.pt,results.json,history.csv}
  GAT/{best_model.pt,results.json,history.csv}
  GINE/{best_model.pt,results.json,history.csv}
  ProtT5_GINE/{best_model.pt,results.json,history.csv}
  all_models_results.csv
```

`results.json` includes mean AUPRC, per-label AUPRC, mean AUROC, F1-micro,
F1-macro, exact accuracy, label accuracy, epochs, training time, parameter
count, and the exact split-representation policy.

## Sources checked

The paper/code mapping and limitations are in `PAPERS.md`; BibTeX entries are
in `references.bib`. Official repositories are linked there rather than copied
or silently modified.

