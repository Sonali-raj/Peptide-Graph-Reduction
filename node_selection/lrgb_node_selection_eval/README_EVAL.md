# Predictive evaluation of selected original-node LRGB graphs

This is an **additional evaluator** for the five selection baseline outputs.
It does not overwrite the original trainer or the previously saved graphs.
`original_reference.py` is an unchanged copy of the original Frozen
ProtT5+GINE trainer supplied by the user; the fourth model imports its model,
metrics and loss. The graph-only GCN/GAT/GINE models use the same atom input,
mass-aware mean/sum readout, split and ten-label BCE objective. These are
comparison architectures, not an assertion that a particular paper used them.

Training = selected Fold1. Checkpoint selection = original Fold2.
Final evaluation = original Test. The original trainer's valid-standard-sequence
filter applies to **all** four models for comparable split membership; the
retained sample counts appear in the log. ProtT5 vectors come from the existing
verified cache, with the full original sequence (the selected molecular graph
contains fewer atoms). The loader maps selected nodes to original atom indices,
filters real raw bond features in original edge order, and aborts on mismatch.

Extract `lrgb_node_selection_eval.zip` in the EXISTING
`.../Application/Condensation/lrgb_node_selection` directory, where
`runs/selection_r0p5_fold1/` exists. Run from that folder in `prott5-gine`:

```bash
# First smoke: graph-only GCN, selected betweenness Fold1 (64 train graphs).
CUDA_VISIBLE_DEVICES=0 python -u train_selection_models.py \
  --data-dir /home/sonali/my_conda_project/Application/Coarsening/data \
  --selection-dir runs/selection_r0p5_fold1 \
  --out-dir runs/eval_smoke_betweenness \
  --methods betweenness --models gcn \
  --smoke --epochs 2 --patience 2 --batch-size 8 --device cuda:0
```

Then run the first full comparison. Make sure the smoke output says `TEST` and
the saved graph and raw-bond alignment checks pass before running it:

```bash
CUDA_VISIBLE_DEVICES=0 python -u train_selection_models.py \
  --data-dir /home/sonali/my_conda_project/Application/Coarsening/data \
  --selection-dir runs/selection_r0p5_fold1 \
  --prot-cache /home/sonali/coarsening_application/runs/lrgb_prott5_gine_seed42/cache/Rostlab_prot_t5_xl_uniref50.pt \
  --out-dir runs/eval_betweenness_full \
  --methods betweenness --models gcn gat gine prott5_gine \
  --epochs 150 --patience 25 --batch-size 64 --device cuda:0 \
  > eval_betweenness_full.log 2>&1
```

Each completed model saves its own `results.json`, best checkpoint, and a
progressively updated `summary.csv`. Models run sequentially. For all five
methods, change `--methods` to `random degree pagerank kcore betweenness` and
choose a **fresh** out-dir. This can require significant GPU time; test one
method first. If `--prot-cache` is incompatible with this script's original
trainer metadata digest, the run aborts rather than silently changing vectors.

The code has been syntax checked and its four model forward/backward paths
were tested on three uploaded graphs with placeholder raw bonds and ProtT5
vectors. The real raw-bond and cache paths must be checked on the workstation.
No predictive mAP is included in this package.
