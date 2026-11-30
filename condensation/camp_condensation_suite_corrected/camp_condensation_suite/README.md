# CAMP custom condensation adaptations — corrected comparison settings

Read CORRECTIONS.md before reporting results: these are not official reproductions.
Only train is reduced; validation and test are original.

Run from molecular_benchmark with the prott5-gine environment:

```bash
python camp_condensation_suite/test_toy.py
python camp_condensation_suite/launch.py --data-dir runs/amp_two_dataset_methods/input/CAMP --prott5-cache runs/camp_prott5_embeddings.pt --out runs/camp_condensation_smoke_corrected --gpus 0,2,3 --smoke-test
python camp_condensation_suite/launch.py --data-dir runs/amp_two_dataset_methods/input/CAMP --prott5-cache runs/camp_prott5_embeddings.pt --out runs/camp_condensation_full_corrected --gpus 0,2,3 --ratio 0.5
```

Use only currently free GPUs. Launcher schedules four train-only reduction jobs and sixteen downstream model evaluations across the selected GPUs. ProtT5 embeddings are reused by exact peptide sequence from the prior coarsening cache (plain sequence dictionary or nested embeddings dictionary). No new ProtT5 encoding required. Each output directory must be new.

Full training: 100 epochs, patience 15, batch 32, hidden 64, 3 layers, Adam. Default condensation batch 8 and kernel synthetic sample count 16 limit memory on 11GB devices; these are custom reduction settings, separate from classifier settings. Reduce condensation batch size if CUDA memory is insufficient; do not silently change downstream classifier batch size for comparisons.

Outputs: method/condensed.pt, method/manifest.json, method/model/results.json, summary.csv, logs/. manifest records achieved total-node ratio, since selecting whole graphs may not hit exactly 0.5. Soft synthetic labels and latent node residuals are supported. Source peptide sequence vectors stay frozen.

Syntax checked in the supplied workspace; actual torch/PyG GPU execution and real CAMP results require workstation smoke/full runs. test_toy.py checks all 16 tiny model evaluations, not official-method correctness.
