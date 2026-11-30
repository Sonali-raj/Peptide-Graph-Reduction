#!/usr/bin/env python3
"""Train the exact batch GINE on original CAMP and YADAMP train/val/test graphs.

Run after run_amp_batch.py prepared input/<dataset>/*.pt. Set
CUDA_VISIBLE_DEVICES to one free physical GPU, e.g. 0.
"""
import random

import numpy as np
import torch

from run_amp_batch import DATASETS, args_parser, fit


def main():
    a = args_parser()
    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(a.seed)
    print(f"Original baseline device: {'cuda' if torch.cuda.is_available() else 'cpu'}", flush=True)
    for dataset in DATASETS:
        result = a.out / "original" / dataset / "result.json"
        if result.exists():
            print(f"SKIP completed original/{dataset}: {result}", flush=True)
            continue
        inputs = a.out / "input" / dataset
        original = {split: torch.load(inputs / f"{split}.pt", map_location="cpu", weights_only=False)
                    for split in ("train", "val", "test")}
        print(f"TRAIN original/{dataset}: "
              + ", ".join(f"{split}={len(graphs)}" for split, graphs in original.items()), flush=True)
        fit(a, "original", dataset, original, None)


if __name__ == "__main__":
    main()
