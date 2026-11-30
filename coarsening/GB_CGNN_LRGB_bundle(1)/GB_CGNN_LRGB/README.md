# GB-CGNN on LRGB Peptides-func

This folder is independent of the SCAL, GW, NOPE, and other coarsening folders.
It adapts the paper **Efficient and Scalable Granular-ball Graph Coarsening
Method for Large-scale Graph Node Classification** to molecular graph-level
classification.

The uploaded official snapshot was inspected on 23 September 2026. It contains
TensorFlow-1/Cluster-GCN-era training code (`tensorflow-gpu>=1.12.0`,
`networkx==1.11`) and therefore cannot be dropped unchanged into the current
PyTorch/PyG LRGB pipeline. Its complete `GB_graph_metis.py` implementation was
used as the algorithmic reference for this molecular-graph adapter.

The official trainer uses granular balls as Cluster-GCN minibatches over the
original nodes; it does not train a graph-classification model on contracted
supernodes. Contracting each molecule and predicting one graph label vector is
therefore an explicit task adaptation in both variants below.

## Exact experiment protocol

| Stage | Data used |
|---|---|
| Coarsening | Original Fold1 only |
| Model training | Paper-adaptive GB-CGNN Fold1 only |
| Original Fold1 mixing | 0.0 |
| Validation/model selection | Original Fold2 |
| Final evaluation | Original Test |
| Model | GCN + 20-step RWSE; no ProtT5 |

The paper's method is adaptive and does **not** natively request a retained-node
ratio. Its graph is also one large node-classification network rather than a
collection of molecular graphs. The adapter preserves these paper mechanisms:

1. METIS initialization into approximately `sqrt(N)` granular balls.
2. Two highest-degree nodes as binary split centers.
3. Two-source BFS/shortest-path assignment, with ties assigned to center A.
4. Granular-ball quality `internal_edges / nodes`.
5. Inter-ball edges become coarse edges.

For an optional fixed-ratio experiment, `--target-policy exact` continues the same BFS
splitting until `ceil(0.5 * N)` supernodes exist. When the paper's strict
quality-improvement condition would stop early, the adapter records the split
under `forced_target_splits`. This distinction is saved in every graph and in
the manifest; therefore the fixed-ratio result must be described as an
**LRGB target-ratio adaptation of GB-CGNN**, not as the unchanged paper method.

## Files

- `coarsen_lrgb_gbcgnn.py`: coarsens molecular graphs and writes a manifest.
- `train_gcn_rwse_lrgb_gbcgnn_aligned.py`: aligned GCN+RWSE training/evaluation.
- `gbcgnn_lrgb_shared.py`: shared LRGB loading, validation, and metric helpers.
- `requirements.txt`: the one additional package required by the coarsener.

Keep all three Python files together.

## 1. Place the folder

Extract/copy this folder to:

```text
/home/sonali/my_conda_project/Application/Coarsening/repositories/GB_CGNN_LRGB
```

Then:

```bash
cd /home/sonali/my_conda_project/Application/Coarsening/repositories/GB_CGNN_LRGB
conda activate prott5-gine
python -m pip install pymetis
python -m py_compile *.py
mkdir -p /home/sonali/my_conda_project/Application/Coarsening/logs
```

## 2. Paper-faithful coarsening smoke test

This checks ten graphs from every split and does not use a GPU:

```bash
python -u coarsen_lrgb_gbcgnn.py \
  --data-dir /home/sonali/my_conda_project/Application/Coarsening/data \
  --folds Fold1 \
  --target-policy paper \
  --tag GBCGNN_PAPER_SMOKE_s42 \
  --seed 42 \
  --limit-per-fold 10 \
  --overwrite
```

Expected final line:

```text
Saved manifest: .../coarsened_GBCGNN_PAPER_SMOKE_s42_manifest.json
```

The manifest reports the achieved retained ratio; no ratio is forced.

## 3. Coarsen complete Fold1 with the paper rule

```bash
nohup python -u coarsen_lrgb_gbcgnn.py \
  --data-dir /home/sonali/my_conda_project/Application/Coarsening/data \
  --folds Fold1 \
  --target-policy paper \
  --tag GBCGNN_PAPER_s42 \
  --seed 42 \
  --resume \
  > /home/sonali/my_conda_project/Application/Coarsening/logs/gbcgnn_paper_s42_full.log 2>&1 & echo $!
```

Monitor:

```bash
tail -f /home/sonali/my_conda_project/Application/Coarsening/logs/gbcgnn_paper_s42_full.log
```

Wait for the saved-manifest line before training.

## 4. Preflight the complete GCN experiment

```bash
python -u train_gcn_rwse_lrgb_gbcgnn_aligned.py \
  --data-dir /home/sonali/my_conda_project/Application/Coarsening/data \
  --metadata-dir /home/sonali/my_conda_project/Application/Coarsening/data/lrgb_sequence_metadata \
  --out-dir /home/sonali/my_conda_project/Application/Coarsening/results/gcn_rwse_gbcgnn_paper_aligned_s42 \
  --modes gbcgnn \
  --gbcgnn-tag GBCGNN_PAPER_s42 \
  --seed 42 \
  --preflight \
  --no-wandb
```

Expected final line:

```text
PREFLIGHT PASSED: all labels, hashes, files, and splits are aligned.
```

## 5. GCN smoke test

Choose a free physical GPU. If GPU 3 is free:

```bash
CUDA_VISIBLE_DEVICES=3 python -u train_gcn_rwse_lrgb_gbcgnn_aligned.py \
  --data-dir /home/sonali/my_conda_project/Application/Coarsening/data \
  --metadata-dir /home/sonali/my_conda_project/Application/Coarsening/data/lrgb_sequence_metadata \
  --out-dir /home/sonali/my_conda_project/Application/Coarsening/results/gcn_rwse_gbcgnn_paper_aligned_smoke \
  --modes gbcgnn \
  --gbcgnn-tag GBCGNN_PAPER_s42 \
  --device cuda:0 \
  --seed 42 \
  --smoke-test \
  --no-amp \
  --no-wandb
```

The loading lines must be:

```text
Loading gbcgnn Fold1
Loading original Fold2
Loading original Test
```

## 6. Full GCN + RWSE run

```bash
nohup env CUDA_VISIBLE_DEVICES=3 python -u train_gcn_rwse_lrgb_gbcgnn_aligned.py \
  --data-dir /home/sonali/my_conda_project/Application/Coarsening/data \
  --metadata-dir /home/sonali/my_conda_project/Application/Coarsening/data/lrgb_sequence_metadata \
  --out-dir /home/sonali/my_conda_project/Application/Coarsening/results/gcn_rwse_gbcgnn_paper_aligned_s42 \
  --modes gbcgnn \
  --gbcgnn-tag GBCGNN_PAPER_s42 \
  --device cuda:0 \
  --seed 42 \
  --epochs 250 \
  --batch-size 200 \
  --hidden-dim 235 \
  --layers 6 \
  --post-layers 3 \
  --dropout 0.1 \
  --lr 0.001 \
  --weight-decay 0 \
  --warmup-epochs 5 \
  --no-amp \
  --no-wandb \
  > /home/sonali/my_conda_project/Application/Coarsening/logs/train_gcn_rwse_gbcgnn_paper_aligned_s42.log 2>&1 & echo $!
```

Monitor:

```bash
tail -f /home/sonali/my_conda_project/Application/Coarsening/logs/train_gcn_rwse_gbcgnn_paper_aligned_s42.log
```

This run has no `--original-train-fraction` argument because original Fold1
mixing is fixed at zero.

## Optional fixed 50%-retained adaptation

To study the paper's unforced stopping rule, use a different tag and output:

```bash
python -u coarsen_lrgb_gbcgnn.py \
  --data-dir /home/sonali/my_conda_project/Application/Coarsening/data \
  --folds Fold1 \
  --retain-ratio 0.5 \
  --target-policy exact \
  --tag GBCGNN_r0p5_s42 \
  --seed 42 \
  --resume
```

This reaches approximately 50% retained nodes per graph. Forced splits are
counted in the manifest, so report it as a target-ratio adaptation rather than
the unchanged paper method.
