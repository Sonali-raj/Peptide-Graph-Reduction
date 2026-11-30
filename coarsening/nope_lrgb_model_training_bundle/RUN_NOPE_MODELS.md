# NOPE r0.5: aligned Peptides-func evaluation

Place both new adapters beside the existing companion files in
`molecular_benchmark/`:

- `train_prott5_gine_lrgb_nope_aligned.py` requires
  `train_prott5_gine_lrgb_scal_vn.py`.
- `train_gcn_rwse_lrgb_nope_aligned.py` requires
  `train_gcn_rwse_lrgb_scal_vn.py`, which in turn requires the ProtT5 SCAL
  companion.

The evaluation protocol is fixed to NOPE Fold1 training, original Fold2
validation, original Test evaluation, and zero original-Fold1 mixing.

## ProtT5 + GINE preflight and smoke test

```bash
python -u train_prott5_gine_lrgb_nope_aligned.py \
  --data-dir /home/sonali/my_conda_project/Application/Coarsening/data \
  --metadata-dir /home/sonali/my_conda_project/Application/Coarsening/data/lrgb_sequence_metadata \
  --out-dir /home/sonali/my_conda_project/Application/Coarsening/results/prott5_gine_nope_r0p5_mix0p0_s42 \
  --modes nope \
  --nope-tag NOPE_r0p5_s42 \
  --original-train-fraction 0.0 \
  --seed 42 \
  --preflight

CUDA_VISIBLE_DEVICES=3 python -u train_prott5_gine_lrgb_nope_aligned.py \
  --data-dir /home/sonali/my_conda_project/Application/Coarsening/data \
  --metadata-dir /home/sonali/my_conda_project/Application/Coarsening/data/lrgb_sequence_metadata \
  --out-dir /home/sonali/my_conda_project/Application/Coarsening/results/prott5_gine_nope_r0p5_mix0p0_s42 \
  --modes nope \
  --nope-tag NOPE_r0p5_s42 \
  --original-train-fraction 0.0 \
  --device cuda:0 \
  --seed 42 \
  --smoke-test \
  --no-amp
```

## ProtT5 + GINE full run

```bash
nohup env CUDA_VISIBLE_DEVICES=3 python -u train_prott5_gine_lrgb_nope_aligned.py \
  --data-dir /home/sonali/my_conda_project/Application/Coarsening/data \
  --metadata-dir /home/sonali/my_conda_project/Application/Coarsening/data/lrgb_sequence_metadata \
  --out-dir /home/sonali/my_conda_project/Application/Coarsening/results/prott5_gine_nope_r0p5_mix0p0_s42 \
  --modes nope \
  --nope-tag NOPE_r0p5_s42 \
  --original-train-fraction 0.0 \
  --device cuda:0 \
  --seed 42 \
  --epochs 200 \
  --patience 30 \
  --batch-size 64 \
  --hidden-dim 128 \
  --layers 6 \
  --dropout 0.2 \
  --lr 0.001 \
  --weight-decay 0.00001 \
  --no-amp \
  > ../logs/train_prott5_gine_nope_r0p5_mix0p0_s42.log 2>&1 & echo $!
```

## GCN + RWSE preflight and smoke test

```bash
python -u train_gcn_rwse_lrgb_nope_aligned.py \
  --data-dir /home/sonali/my_conda_project/Application/Coarsening/data \
  --metadata-dir /home/sonali/my_conda_project/Application/Coarsening/data/lrgb_sequence_metadata \
  --out-dir /home/sonali/my_conda_project/Application/Coarsening/results/gcn_rwse_nope_r0p5_mix0p0_s42 \
  --modes nope \
  --nope-tag NOPE_r0p5_s42 \
  --seed 42 \
  --preflight \
  --no-wandb

CUDA_VISIBLE_DEVICES=3 python -u train_gcn_rwse_lrgb_nope_aligned.py \
  --data-dir /home/sonali/my_conda_project/Application/Coarsening/data \
  --metadata-dir /home/sonali/my_conda_project/Application/Coarsening/data/lrgb_sequence_metadata \
  --out-dir /home/sonali/my_conda_project/Application/Coarsening/results/gcn_rwse_nope_r0p5_mix0p0_s42 \
  --modes nope \
  --nope-tag NOPE_r0p5_s42 \
  --device cuda:0 \
  --seed 42 \
  --smoke-test \
  --no-amp \
  --no-wandb
```

## GCN + RWSE full run

```bash
nohup env CUDA_VISIBLE_DEVICES=3 python -u train_gcn_rwse_lrgb_nope_aligned.py \
  --data-dir /home/sonali/my_conda_project/Application/Coarsening/data \
  --metadata-dir /home/sonali/my_conda_project/Application/Coarsening/data/lrgb_sequence_metadata \
  --out-dir /home/sonali/my_conda_project/Application/Coarsening/results/gcn_rwse_nope_r0p5_mix0p0_s42 \
  --modes nope \
  --nope-tag NOPE_r0p5_s42 \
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
  > ../logs/train_gcn_rwse_nope_r0p5_mix0p0_s42.log 2>&1 & echo $!
```
