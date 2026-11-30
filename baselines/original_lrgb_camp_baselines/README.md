# Original LRGB and CAMP baselines

Original training, original validation, original test. No node selection, coarsening or condensation. Node retention is 1.0. Five models per dataset = ten runs, seed 42.

## Settings

| Dataset | Model | Layers | Hidden | Dropout | Heads |
|---|---|---:|---:|---:|---:|
| CAMP | GCN | 4 | 128 | .20 | — |
| CAMP | GAT | 6 | 128 | .20 | 4 |
| CAMP | GINE | 6 | 128 | .20 | — |
| CAMP | ProtT5+GINE | 6 | 128 | .20 | — |
| CAMP | GCN+RWSE | 4 | 128 | .20 | — |
| LRGB | GCN | 4 | 192 | .35 | — |
| LRGB | GAT | 4 | 192 | .35 | 4 |
| LRGB | GINE | 6 | 128 | .20 | — |
| LRGB | ProtT5+GINE | 6 | 128 | .20 | — |
| LRGB | GCN+RWSE | 4 | 192 | .35 | — |

CAMP GAT 4 heads and the GCN+RWSE settings are stated defaults because those were unspecified. RWSE retains the earlier 20 walk steps, 28 projected dimensions and 3-layer readout. Its graph depth/width/dropout now follow the respective GCN. These RWSE settings differ from the older GW-KGC runner (235 hidden, 6 layers, .1 dropout).

AdamW lr .0005, weight decay .0002, max 250 epochs, patience 50, requested batch 64. Class weighting uses training labels only. Model selection uses validation AP/mAP only. No test-time checkpoint selection. Dropout, residual updates and pooling reuse earlier runner implementations; changing architecture hyperparameters means these are new runs, not reproductions of old reported values.

## Data and sample policy

CAMP reuses the existing train.pt/val.pt/test.pt (1600/400/406) under Application/Coarsening/molecular_benchmark/runs/amp_two_dataset_methods/input/CAMP. Exact sequence duplicates/overlaps are rejected.

LRGB reuses data_split/graphs_Fold1, graphs_Fold2, graphs_Test and lrgb_sequence_metadata. Missing bond features are restored from lrgb_raw with label checks. All five LRGB models use the SAME valid-sequence cohort from the earlier ProtT5/selection runner: 10772 train, 2307 validation, 2311 test (15390 total). 145 official samples are excluded. This is NOT the full 15535 official-sample graph-only benchmark; note that distinction in paper comparisons. No nodes/edges are removed from any retained graph. The original official splits are preserved, and sequence overlaps are counted in the audit.

Paths can be changed with --camp-input, --lrgb-data, --lrgb-metadata. Metadata may be fetched using the earlier helper if missing; existing local copies are preferred.

## Start

Unzip into Application/Coarsening/original_baselines and activate prott5-gine.

```bash
python run_original.py --preflight-only --gpus 0 1 2 3
nohup python -u run_original.py --gpus 0 1 2 3 --out runs/original_seed42 > launch.log 2>&1 & echo $!
```

Preflight validates full inputs and tests each selected physical GPU by its NVIDIA UUID. The full launcher additionally runs forward/backward shape checks on synthetic graphs for all ten configurations before preparing ProtT5 caches. Cache preparation runs sequentially on the first GPU; once prepared, four training jobs run concurrently, taking the next job automatically as each finishes. The launcher stays alive until all workers finish. A filesystem lock prevents duplicate launches targeting the same output directory, including while child workers still run.

Use --gpus 0 2 if only two devices pass. Do not install/change PyTorch or CUDA to run this package. Existing environment needs numpy, sklearn, torch, torch_geometric, ogb, tqdm, transformers, sentencepiece and accelerate for low-memory ProtT5 loading.

Caches: earlier sequence-keyed CAMP and global-ID LRGB ProtT5 caches are discovered and reused, including CAMP selection prepared/prott5.pt. Explicit --camp-prot-cache and --lrgb-prot-cache are supported. Only missing vectors are encoded with a frozen encoder. Long sequences are rejected rather than silently truncated. All split sequences can be encoded by a frozen model without training on validation/test labels.

Optional end-to-end smoke (small subset; separate output):

```bash
python -u run_original.py --gpus 0 1 2 3 --smoke --out runs/original_smoke
```

On CUDA OOM a job restarts from scratch with batch size halved down to 4. Effective batch size is saved in results.json; report changes when comparing training times. Other errors are logged and the queue continues; the final launcher exits nonzero if any jobs failed. Fix the cause and relaunch with the same configuration to skip completed jobs. Interrupted jobs restart training; this is not exact optimizer-state resume. Use a fresh output directory when changing settings.

## Progress and results

```bash
python run_original.py --status --out runs/original_seed42
tail -n 30 launch.log
python run_original.py --summarize --out runs/original_seed42
```

Per job: DATASET/MODEL/train.log, worker.json, best.pt, results.json, history.json, predictions.npz. Combined summary.csv is built when the queue ends or on --summarize. Preparation, encoder caching and RWSE computation time are excluded from training_minutes (training epochs only).

LRGB metrics: mAP, mean AUROC, micro/macro F1, exact accuracy, label accuracy, micro precision/recall and per-label AP/AUROC. A label without both classes has AUROC=null and is excluded from mean AUROC; AP is null if no positives.

CAMP metrics: AP, AUROC, F1, precision, recall, accuracy, balanced accuracy, MCC, specificity plus macro F1. Each binary run has two summary rows: fixed threshold .5 and threshold selected by maximum validation F1. Never optimize the threshold on test labels. Score min/max and positive prediction counts accompany results. Predictions include sample IDs; test label order is checked against source graphs before saving results.

## Validation performed for this package

Syntax/CLI checks, CPU binary and multilabel metric regression checks (including AP=1 with F1=0), alignment guard, summary export, duplicate-launch lock and simulated ten-job/four-GPU scheduling passed. This creation workspace has no PyTorch/PyG or CUDA, so neural training has NOT been executed here. Workstation model forward/backward checks and full input/CUDA checks are included to catch runtime issues before expensive training. No zero-error guarantee is possible without your workstation data/runtime.

Source families: camp_node_selection.zip, train_prott5_gine_lrgb(3).py, train_gcn_rwse_lrgb_gw_kgc_aligned.py. Helpers were extracted to remove selection/coarsening dependencies; they do not modify the original project files.
