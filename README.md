# Peptide Graph Reduction

Research artifact for **Towards Understanding Graph Reduction for Peptide Property Prediction [Experiment, Analysis & Benchmark]**.

## Overview

This repository collects experimental implementations for graph coarsening, graph condensation and node selection on LRGB Peptides-func and CAMP. It includes graph-only and sequence-augmented prediction models, structural diagnostics and supplementary structural results. The experimental protocol reduces training representations and evaluates prediction models on original validation and test graphs.

## Repository organization

| Directory | Contents | Related paper tables |
| --- | --- | --- |
| `baselines/` | Original graph training and LRGB configuration selection | 1–2 |
| `coarsening/` | Method adapters and training runners for UGC, SCAL-VN, GW-KGC, NOPE and GB-CGNN | 1–2 |
| `node_selection/` | Random, degree, PageRank, k-core and betweenness selection and evaluation | 3–4 |
| `condensation/` | LRGB and CAMP condensation adaptations | 5–6 |
| `structural_analysis/` | Paired graph diagnostics and corpus-level condensation analysis | 7–10 |
| `results/` | Structural summary CSVs, source tables and figures | 7–10 |
| `additional_scripts/` | Standalone coarsening and training scripts | 1–2 |
| `docs/` | Verification status and file inventory | — |

Table associations identify relevant source packages, not independently verified reproductions.

## Setup and usage

1. Prepare LRGB Peptides-func and CAMP using the dataset instructions in the relevant package README. Preserve original train, validation and test splits and record any sequence filtering.
2. Set up the Python environment using package-specific requirements. The experiments use PyTorch, PyTorch Geometric and, where applicable, RDKit, OGB and Transformers with frozen ProtT5 embeddings.
3. Configure dataset paths, model settings and pretrained embedding caches. Several runners expect a shared workstation layout; consult their original README before execution and use the documented path overrides or arrange dependencies accordingly.
4. Run the corresponding baseline or reduction package, select checkpoints on original validation data, and evaluate on original test data. Refer to package READMEs for commands and protocol details.
5. For structural summaries, consult `results/structural_paper_comparison/structural_paper/README.md` and the corresponding CSV files.

Individual experiment packages retain their original internal structure. Multiple script versions are included; they are not interchangeable without checking their configurations.

## Verification status

This is a development-stage artifact. Source syntax has been checked, but end-to-end training has not been rerun. Final predictive outputs, selected configurations and exact script-to-table correspondence remain to be confirmed. See [verification and limitations](docs/VERIFICATION.md) for details.

Third-party code and datasets remain subject to their respective licenses. No repository-wide license is assigned pending review.
