#!/bin/bash
# Build the final presentation after run.sh has finished (its report job writes tables/ and figures/).
#   bash Report/build_deck.sh          -> Report/ABIDE_presentation.pptx  (+ text-fit check)
# Quick (seconds), login node is fine: only reads the result tables and figures, no training.
set -euo pipefail
ABIDE=/data/users4/pyunisov1/abide
cd "$ABIDE"
[ -f tables/T1_main_benchmark.csv ] || { echo "no tables/: the run.sh report job has not finished yet" >&2; exit 1; }
PY=/data/users4/pyunisov1/.venv/bin/python
$PY Report/build/make_visuals.py
PYTHONPATH=Report/build/pylib $PY Report/build/build_deck.py
