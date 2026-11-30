#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -u run_experiment.py --method mirage --ratio 0.5 "$@" 2>&1 | tee "mirage_r0p5.log"
