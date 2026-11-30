# Saved LRGB coarsening comparison with original-selected configurations

Run in the existing `prott5-gine` environment. Put this folder beside `original_baselines` and `lrgb_original_tuning`. This package does not contain coarsening algorithms and never partitions graphs.

Protocol: 25 independent models (5 saved coarsening methods x 5 models); train from scratch on saved Fold1 coarsened graphs corresponding to the original baseline's training IDs. Validation and test use the baseline's original graphs and original sample order. Frozen full-sequence ProtT5 vectors are reused. Includes GCN, GAT, GINE, GCN+RWSE, ProtT5+GINE.

Winner configuration is read from `../lrgb_original_tuning/runs/lrgb_tuning_seed42/winners.json`, including weight decay, atom encoder, pooling, class weighting, scheduler and GAT's four heads. Requested layers/hidden/dropout/LR are checked against the supplied table. Defaults: seed42, batch64, maximum350 epochs, patience70. The original best epochs are not fixed training limits: checkpoints are selected by original validation mAP and tested once after training. No test-driven trial selection is performed.

## Start

```bash
conda activate prott5-gine
cd /home/sonali/my_conda_project/Application/Coarsening/lrgb_coarse_best
python run_coarse_best.py --discover-only
nohup python -u run_coarse_best.py --gpus 0 1 2 3 > launch.log 2>&1 &
```

Discovery scans old application locations and prints every recognized `coarsened_*_Fold1` directory with the number of missing required original training IDs. Resolved paths are deduplicated. Only one complete candidate per method permits automatic launch. Missing or multiple candidates cause a clear stop before training. To choose among variants, supply `--map selected.json` where the keys are exactly `UGC`, `SCAL`, `NOPE`, `GW-KGC`, `GB-CGNN` and values are absolute paths to the chosen Fold1 directories. Do not select arbitrary ratios: choose the versions you intend to compare. `selected_paths.json` and `experiment.json` record the selection.

`--roots PATH1 PATH2` extends/replaces the search roots. `--baseline PATH` and `--winners PATH` override original run locations. `--preflight-only` prepares all data and runs model checks without training.

The launcher validates every coarse membership and label, checks hashes when provided, and verifies training IDs before training. Five method caches are prepared sequentially on CPU; then all architectures pass forward/backward checks on real saved coarse and original batches on a tested GPU. Four GPU workers use GPU UUIDs and start the next available job automatically. Failed jobs are logged and other queued jobs continue; any failure makes the launcher exit nonzero. Duplicate launchers using the same output are blocked. CUDA OOM retries restart that job with a smaller batch (down to4); effective batch size is saved.

## Representation

Saved node/edge topology and cluster memberships are reused. Original atom categories are aggregated through saved memberships into mean categorical composition. This preserves atom information for categorical AtomEncoder; averaged categorical IDs are never rounded into fake categories. For normal GCN/GAT/GINE/ProtT5+GINE, supernode encodings equal mean fine-atom embeddings; original nodes use the identical one-hot representation. Existing14-column bond features are reused where available. UGC/NOPE bond features are reconstructed from original bonds and saved memberships on the existing edges, using mean bond one-hots and log2(1+multiplicity). Internal bonds are omitted only when the saved topology already omits their diagonal edge. Node-mass weighted pooling matches the original implementation.

GCN+RWSE uses the original winner's20-step topology RWSE and its unweighted symmetric topology normalization, now evaluated on saved coarse edges. Saved method-specific edge weights are not substituted for the original model's normalization. Computing features on a saved topology does not recoarsen it. Original validation/test RWSE caches are reused when available, with label/topology/order checks. Actual train node retention is audited rather than assuming every method has50% retention.

## Status and results

```bash
python run_coarse_best.py --status
python run_coarse_best.py --summarize
tail -n 40 launch.log
```

Output: `runs/coarse_best_seed42/all_results.csv`, plus `METHOD/LRGB/MODEL/results.json`, `predictions.npz`, `history.json`, `best.pt`, `train.log`. Metrics: test mAP, meanAUROC, micro/macroF1, exact graph accuracy, label accuracy, microprecision, microrecall, threshold0.5, per-labelAP/AUROC inJSON, prediction counts/range, best epoch, validationmAP, trainingminutes and retention ratio. These are the same metrics as the original tuning summary.

Restart the same command to skip completed configurations and retry failed jobs; prepared caches are reused. If source graphs or the original baseline cache change, use a fresh `--out` to force re-auditing and regenerate adapters. The package needs the workstation's existing Torch/PyG/OGB/scikit-learn stack. Only Python syntax/CLI and filesystem discovery have been checked in the delivery environment; actual CUDA/model checks run on the workstation before training. No measured results or runtime guarantee are claimed.
