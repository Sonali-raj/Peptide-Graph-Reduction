# LRGB original graph validation tuning

Run from Application/Coarsening/lrgb_original_tuning. This is a new package; it does not overwrite original baseline outputs.

## Launch

```bash
conda activate prott5-gine
nohup python -u tune_lrgb.py --gpus 0 1 2 3 \
  --baseline ../original_baselines/runs/original_seed42 \
  --out runs/lrgb_tuning_seed42 \
  > tuning.log 2>&1 & echo $!
```

Default: GCN, GAT, GINE, ProtT5+GINE, GCN+RWSE; 4 trials each = 20 runs. First four jobs are the ProtT5+GINE trials. Four GPU UUID-verified workers dynamically take the next pending job. Max 350 epochs, patience 70, batch 64, seed 42. CUDA OOM restarts a job with smaller batches down to 4. Final effective batch is recorded. No automatic CPU fallback or modification of your CUDA installation.

Prepared original-baseline data, frozen ProtT5 cache and RWSE are reused through symlinks. The original baseline must already be completed, as in your latest log. No atom conversion or ProtT5 re-encoding is needed.

## Trials

| Trial | Hidden | Layers | Dropout | LR | Weight decay | Atom encoding | Pool | Positive loss weight | LR schedule |
|---|---:|---:|---:|---:|---:|---|---|---|---|
| deep8 | 128 | 8 | .20 | .0005 | .0002 | linear | mean + sum | full | constant |
| atom_bce6 | 192 | 6 | .10 | .001 | .0001 | OGB categorical | mean | none | warmup + cosine |
| atom_bce8 | 192 | 8 | .20 | .0005 | .0001 | OGB categorical | mean | none | warmup + cosine |
| atom_sqrt6 | 256 | 6 | .20 | .0005 | .0002 | OGB categorical | mean + sum | sqrt | warmup + cosine |

For deep8 GCN, GAT and GCN+RWSE hidden=192, dropout=.35. GAT always has 4 heads. RWSE always uses categorical one-hot composition input and mean pooling (as the previous RWSE architecture), 20 steps, 28 projected dimensions and a 3-layer readout. AtomEncoder/pool changes apply to the other four models.

The categorical encoding uses OGB AtomEncoder to embed each atom's categorical feature columns. Unweighted BCE and sqrt-weighted BCE are search alternatives to the earlier full positive-class weighting; the reason for low previous graph-only mAP has NOT been established. These are new hyperparameter/model variants, not controlled single-factor ablations.

Cosine trials use 5-epoch warmup, cosine decay with a .05 LR multiplier floor. AdamW; gradient clipping 5. Frozen ProtT5 embeddings stay frozen. Graph layers use residual updates and BatchNorm as in the earlier models.

## Validation and testing

All 20 trials fit only on original training graphs and select checkpoints by validation mAP. They save validation metrics/predictions, not test metrics. Once every trial has finished successfully, the best validation result per model is compared with that model's existing baseline validation mAP. The higher validation score wins. Winner selection is written to winners.json BEFORE any new test evaluations. At most one new checkpoint per model is tested; existing-baseline winners reuse their already reported test results.

The older 69.41% test result is NOT automatically included because its validation score, configuration and matching checkpoint are not part of the current baseline folder. Include that run only after its validation score and split/checkpoint alignment are verified. Test performance can fall even if validation mAP improves; no improvement or 69%+ guarantee is possible. Do not switch configurations using test mAP.

## Outputs

```bash
python tune_lrgb.py --status --out runs/lrgb_tuning_seed42
python tune_lrgb.py --summarize --out runs/lrgb_tuning_seed42
```

Per trial: trials/MODEL/TRIAL/train.log, worker.json, LRGB/MODEL/best.pt, results.json, history.json, validation_predictions.npz. Winners: winners.json, per-winner test_results.json/predictions.npz, combined best_results.csv. The combined CSV reports mAP, AUROC, micro/macro F1, exact/label accuracy, micro precision/recall, training time and selection details. Threshold=.5 for label predictions; mAP/AUROC do not depend on that cutoff. Per-label AP/AUROC are in test_results.json.

Read-only progress commands do not start training. Duplicate tuning launch targeting the same out folder is blocked, including while worker children retain the lock. Completed validation runs skip on restart. Failed/interrupted runs restart from scratch; there is no optimizer-state resume. Settings changes require a fresh --out. All trials must succeed before winner testing; if a trial fails, fix it and rerun. Previous completed baseline results are preserved.

Optional only ProtT5+GINE search (4 trials): --models prott5_gine. Use a separate output folder if you later change the model list.

## Comparability

Same original LRGB graph cohort as the completed baseline: 10772/2307/2311 valid-sequence graphs, no nodes removed, official split membership preserved. Existing duplicate-sequence counts are inherited; this search does not change splits. Tuned architectures/settings differ from the earlier reduction runs; evaluate reduced graphs with the selected settings as well before attributing any difference solely to graph reduction.

## Validation performed

Syntax and CLI checks passed. Simulated search exercised 20 validation jobs on 4 slots, automatic next-job dispatch, 5 winner evaluations after the full search, and selection by validation score even when another trial's test score was higher. Neural training is not executable in the creation workspace (PyTorch/PyG unavailable). The launcher therefore performs CUDA and forward/backward checks for all 20 configurations on your workstation before scheduling the full training jobs.
