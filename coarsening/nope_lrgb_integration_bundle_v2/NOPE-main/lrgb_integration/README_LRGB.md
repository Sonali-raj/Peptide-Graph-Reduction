# NOPE integration for LRGB Peptides-func

This folder is an isolated adapter around the upstream NOPE implementation.
It does not modify `main.py`, `model/merge.py`, or any earlier coarsening code.

## Input and saved representation

The current project files are NumPy dictionaries with `node_feats`,
`edge_index`, `labels`, `hash`, and `seq_len`. The adapter preserves that
dictionary interface in every saved coarse graph.

- `node_feats`: modal OGB categorical atom type for every supernode
- `atom_composition`: mean one-hot categorical composition of each supernode
- `edge_weight`: number of fine directed bonds represented by a coarse edge
- `cluster`: fine-node to coarse-node assignment
- `member_ptr`, `member_index`: CSR membership lists
- `coarse_node_size`: number of original atoms in each supernode
- `labels`, `hash`, `seq_len`: unchanged graph-level data

The present LRGB dictionaries do not contain bond features, so this adapter
does not invent `edge_feats`. If a future dataset supplies categorical bond
features, their modal values and full compositions are saved as well.

For the aligned categorical model, use `atom_composition` rather than treating
the modal `x` value as a complete description of a supernode.

## Experiment protocol

All three splits are coarsened and stored, allowing later experiments.  The
immediate strict transfer experiment should use:

```text
coarsened NOPE Fold1 -> training
original Fold2       -> validation/model selection
original Test        -> final evaluation
```

Do not load the coarsened Fold2 or Test directories in that strict experiment.
They are produced only for later comparisons.

## Smoke test

Run this from the NOPE repository root:

```bash
python -u lrgb_integration/coarsen_lrgb_nope.py \
  --data-dir /home/sonali/my_conda_project/Application/Coarsening/data \
  --folds Fold1 Fold2 Test \
  --retain-ratio 0.5 \
  --tag NOPE_r0p5_s42_SMOKE \
  --seed 42 \
  --limit 3
```

Inspect one output file and the manifest before starting the full run.

## Full coarsening

```bash
mkdir -p /home/sonali/my_conda_project/Application/Coarsening/logs

nohup python -u lrgb_integration/coarsen_lrgb_nope.py \
  --data-dir /home/sonali/my_conda_project/Application/Coarsening/data \
  --folds Fold1 Fold2 Test \
  --retain-ratio 0.5 \
  --tag NOPE_r0p5_s42 \
  --seed 42 \
  --resume \
  > /home/sonali/my_conda_project/Application/Coarsening/logs/nope_r0p5_s42_all.log 2>&1 & echo $!
```

Monitor with:

```bash
tail -f /home/sonali/my_conda_project/Application/Coarsening/logs/nope_r0p5_s42_all.log
```

Successful completion ends with:

```text
Saved manifest: .../coarsened_NOPE_r0p5_s42_manifest.json
```

The three output directories are:

```text
data/coarsened_NOPE_r0p5_s42_Fold1
data/coarsened_NOPE_r0p5_s42_Fold2
data/coarsened_NOPE_r0p5_s42_Test
```

`--retain-ratio 0.5` means the target coarse graph contains approximately 50%
of the original atoms. It does not mean removal of only 0.5%.
