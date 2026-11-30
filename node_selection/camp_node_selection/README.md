# CAMP original-node selection: five methods and four models

Methods: random, degree, PageRank, k-core and approximate betweenness (up to
32 sampled source atoms). Ratio is selected/original **nodes per graph**, 0.5
with ceiling rounding. These are the same baseline selection policies used
for LRGB, implemented here without a NetworkX dependency. Numerical ties can
depend on accumulation order; degree and original atom index resolve ties.
There are no merged atoms or new bonds. Retained atom features and real bond
attributes are copied using the same selection mask.

Train = selected CAMP molecular graphs. Validation and test = original CAMP
molecular graphs. Binary CAMP AP is reported; it is not ten-label LRGB mAP.
All models use the same audited sequence/split membership. The four models
are GCN/GAT/GINE and the Frozen ProtT5+GINE architecture pattern from the
LRGB evaluator (192 hidden channels, 4 layers by default), with one binary
output. This is a CAMP task adaptation; no paper reproduction claim is made.

## Required existing input

The input directory defaults to:

```
/home/sonali/my_conda_project/Application/Coarsening/molecular_benchmark/runs/amp_two_dataset_methods/input/CAMP
```

It must contain `train.pt`, `val.pt` and `test.pt`: the lists of original atom
graph dictionaries made by your existing `run_amp_batch.py`. Required fields
are `node_feats` (N x 9), `edge_index` (2 x E), `edge_attr` (E x 3), `labels`
(one binary value), `sequence`, and graph identity `hash`. Existing data files
are read without modification. Change `--input-dir` if that cache lives
elsewhere. The original runner's manifest records filtering and exact-sequence
overlap removal. This runner audits shapes, binary classes and split disjointness
again, failing rather than silently making a different split.

No coarsening repositories or RDKit conversion are required for this package.
Use the existing `prott5-gine` environment; do not reinstall PyTorch.
Dependencies: torch, torch_geometric, numpy, scikit-learn, and (for the fourth
model) transformers, sentencepiece, accelerate. The existing Hugging Face
ProtT5 model cache can be reused. CAMP vectors are computed once in half
precision, excluding EOS, then shared read-only by all workers. Every vector
is matched by its full peptide sequence, not a positional LRGB cache index.

## Extract and check

If the ZIP is in `.../Application/`:

```bash
cd /home/sonali/my_conda_project/Application
mkdir -p Condensation/camp_node_selection
unzip camp_node_selection.zip -d Condensation/camp_node_selection
cd Condensation/camp_node_selection
conda activate prott5-gine

python -u run_camp_selection.py --preflight-only
```

This prepares five selected training datasets and verifies atoms/bonds. It does
not run the neural training paths or download ProtT5. GPU smoke command:

```bash
env -u CUDA_VISIBLE_DEVICES python -u run_camp_selection.py \
  --methods random --models gcn gat gine \
  --gpus 0 --smoke --out runs/camp_selection_smoke
```

It launches a worker for two epochs per model and uses up to 16 samples of
each class per split. Inspect `runs/camp_selection_smoke/gpu_0.log`.
These smoke scores are not benchmark results.

## Full five-method run

Check `nvidia-smi` first and use GPUs available for this experiment. If all four
are free:

```bash
env -u CUDA_VISIBLE_DEVICES nohup python -u run_camp_selection.py \
  --gpus 0 1 2 3 --ratio 0.5 --epochs 250 --patience 50 \
  --out runs/camp_selection_r0p5_p50 \
  > launch.log 2>&1 & echo $!
```

If GW-KGC is still using GPU 1, use `--gpus 0 2 3` instead; the five methods
are queued over the supplied GPUs. With four GPUs the mapping is:

| Physical GPU | Sequential method queue |
| --- | --- |
| 0 | Random, then Betweenness |
| 1 | Degree |
| 2 | PageRank |
| 3 | k-core |

Within each method: GCN, then GAT, then GINE, then ProtT5+GINE. Initial ProtT5
embedding preparation runs on the first supplied GPU before workers launch.
The launcher prints preparation/cache progress to `launch.log`; only after
that does it save `workers.json` and start the model workers. Do not assume a
short launch log means model training has started.

On a repeated invocation with identical input/settings, complete models are
skipped. Incomplete model training restarts that model from scratch; this is
not an exact interrupted-run resume. Active worker detection prevents duplicate
launches into the same output directory. Choose a fresh `--out` for changed
settings. Parent selection caches and worker model checkpoints are separate.

## Check and obtain results

```bash
tail -n 15 launch.log
python check_status.py
python run_camp_selection.py --summarize
```

`summary_all.csv` reports AP, AUROC, F1, precision, recall, accuracy, balanced
accuracy, MCC, specificity, best validation AP, best epoch and training time.
Each model also saves probabilities, history, checkpoint and `results.json`.
The latter contains both fixed threshold 0.5 metrics and metrics at a threshold
chosen on validation to maximize F1. Test AP/AUROC do not depend on threshold.
Never choose the threshold using test labels.

`prepared/per_graph.csv` and `prepared/manifest.json` contain actual node/edge
ratios, disconnections, source counts, input digest and selection time. Model
training time includes epochs/checkpoint evaluation; selection and ProtT5-cache
preparation are additional costs and should be reported separately.

## Validation completed here

Python syntax checks and pure CPU reference tests passed for the selectors,
determinism, original atom preservation and retained bonds. The current workspace
has no PyTorch/PyG; dependency installation was blocked by network access.
Consequently no end-to-end CAMP neural run or CAMP score is claimed here.
Run the workstation preflight and GPU smoke check before the full experiment.
