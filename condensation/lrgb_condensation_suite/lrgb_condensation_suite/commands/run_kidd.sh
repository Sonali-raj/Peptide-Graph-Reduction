#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -u run_experiment.py --method kidd --ratio 0.5 "$@" 2>&1 | tee "kidd_r0p5.log"
