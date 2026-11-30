# Original-node selection on LRGB Peptides-func

This package tests five **untrained baseline policies**: uniform random, degree,
PageRank, k-core, and approximate betweenness. They are not the published
TopKPooling, SAGPool, or other trained graph pooling models. None creates merged
nodes or new bonds: each output is the induced subgraph of selected original
atoms. The peptide-level labels remain unchanged. A 0.5 node ratio does not
imply a 0.5 edge ratio.

## Run on workstation

```bash
cd /home/sonali/my_conda_project/Application/Condensation
mkdir -p lrgb_node_selection
# Extract lrgb_node_selection.zip here (it contains run_selection.py and README.md).
cd lrgb_node_selection

/home/sonali/anaconda3/envs/prott5-gine/bin/python -m pip install networkx
/home/sonali/anaconda3/envs/prott5-gine/bin/python run_selection.py \
  --data-dir /home/sonali/my_conda_project/Application/Coarsening/data \
  --out-dir runs/selection_r0p5_fold1 --folds Fold1 --ratio 0.5
```

For a quick check first, append `--limit 8` and use a different `--out-dir`.
Each method has its own folder containing `Fold1_*.pt` and an audit CSV is
written to `out-dir/per_graph.csv`. Leave **Fold2 and Test original** when
training your models and assessing predictive performance. This script does not
train GCN/GAT/GINE/ProtT5+GINE and cannot output test mAP.

Some of the graph files contain no bond attributes; your original trainer
recovers them from the raw LRGB source. After node selection, bond recovery
must use `selected_original_nodes` to match original atom and bond indices.
Do not use a trainer that assumes pruned atom index `i` equals original atom
index `i`. The frozen ProtT5 vector, if used, still represents the full peptide
sequence; report that policy explicitly.

## Verified sample structural result

One graph from each split, 685 original nodes and 1,382 directed edge entries
total. Ratio 0.5, seed 42. These are *not* held-out prediction scores.

| Selection | Nodes retained | Directed edges retained | Disconnected selected graphs / 3 |
| --- | ---: | ---: | ---: |
| Random | 343/685 | 348/1382 | 3 |
| Degree | 343/685 | 560/1382 | 3 |
| PageRank | 343/685 | 494/1382 | 3 |
| k-core | 343/685 | 618/1382 | 3 |
| Approximate betweenness | 343/685 | 682/1382 | 1 |

The three samples cannot rank methods by test mAP. Most selected graphs become
disconnected at 50% nodes, so interpretation as intact chemical structures is
limited. No model was trained in this sample check.
