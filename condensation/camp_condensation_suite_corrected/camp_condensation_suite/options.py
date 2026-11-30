#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import numpy as np
import torch

from lrgb_condensation.condense import METHODS, run_condensation


def parser():
    p = argparse.ArgumentParser(description="CAMP adaptation worker settings")
    p.add_argument("--method", required=True, choices=sorted(METHODS))
    p.add_argument("--data-dir", type=Path, default=Path("/home/sonali/my_conda_project/Application/Coarsening/data"))
    p.add_argument("--metadata-dir", type=Path, default=None)
    p.add_argument("--prott5-cache", type=Path, default=Path("/home/sonali/my_conda_project/Application/esm2_gine_peptides_func/runs/prott5_full_seed42/Rostlab_prot_t5_xl_uniref50.pt"))
    p.add_argument("--out-root", type=Path, default=Path("runs/condensation"))
    p.add_argument("--ratio", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--models", nargs="+", default=["GCN", "GAT", "GINE", "ProtT5_GINE"])
    p.add_argument("--hidden", type=int, default=64)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--dropout", type=float, default=0.0)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--min-delta", type=float, default=1e-5)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--eval-batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--condense-steps", type=int, default=200)
    p.add_argument("--condense-lr", type=float, default=1e-2)
    p.add_argument("--condense-batch-size", type=int, default=32)
    p.add_argument("--kernel-real-samples", type=int, default=512)
    p.add_argument("--kernel-synthetic-samples", type=int, default=256)
    p.add_argument("--kernel-sigma", type=float, default=2.0)
    p.add_argument("--kernel-ridge", type=float, default=1e-3)
    p.add_argument("--mirage-height", type=int, default=3)
    p.add_argument("--ssl-steps", type=int, default=200)
    p.add_argument("--ssl-lr", type=float, default=1e-3)
    p.add_argument("--ssl-temperature", type=float, default=0.2)
    p.add_argument("--sgdc-farthest-centers", type=int, default=512)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--reuse-condensed", action="store_true")
    p.add_argument("--smoke-test", action="store_true")
    return p


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

