Extract this addon into Application/Coarsening, merging with the existing lrgb_coarse_best folder. It adds run_ugc_r05.py and ugc_r05_algorithm.py and updates the existing queue's final message to report the actual number of runs. Existing dependencies, configs, data and completed results remain required.

Launch: python -u run_ugc_r05.py --gpus 0 1 2 3 --cpu-workers 4
Status: python run_ugc_r05.py --status
Results: python run_ugc_r05.py --summarize

The pipeline builds a new coarsened_UGC_r0p5_a0p5_p500_s42_norm_Fold1 directory from the ORIGINAL baseline's training records, then trains only the five UGC models on four GPUs with automatic queuing. It preserves the original-selected configurations and original validation/test. Max350epochs, patience70, seed42, batch64 as before. No other coarsening method is retrained. Outputs are separate at runs/ugc_r0p5_best_seed42.

The bundled UGC implementation is the previously supplied hashing-based LRGB adaptation: alpha .5, 500 projectors, normalized hash inputs, retain target .5, bin-width search. Target retention is approximate, not forced via a different partitioning algorithm. Graph memberships, labels, edge multiplicities, actual retention and complete input/config audit are saved. Train-only generation uses exactly the original baseline's valid-sequence subset; no coarsened val/test is required. The original common adapter computes model features from these saved memberships.

Coarsening uses CPU workers, not GPU kernels. Model training uses all four CUDA-tested GPU UUIDs, one job per GPU; the fifth starts when a slot is free. Interrupted coarsening resumes existing graphs only when the baseline digest matches. Distinct graph/output names preserve older UGC .1 and all other method results. Failures raise exceptions and stop the dependent stage. If global retention differs from .5 by more than .02, training does not start; audit must be inspected.

Validated here: compilation, CLI and a deterministic NumPy synthetic UGC .5 target/membership check. Torch serialization, the full dataset, and GPU training require the workstation; existing queue preflight checks apply. Runtime and results are not known before execution. The final results CSV has the same metrics as the previous run.
