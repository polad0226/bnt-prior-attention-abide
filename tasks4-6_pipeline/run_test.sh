#!/bin/bash
# Smoke test of tasks 4-6 (~10 min on one GPU): every code path with 2 epochs instead of 200 and
# 2-4 folds per task -> results_test/ (fold files, summaries, tables/, figures/, RESULTS.md).
# Real results/ are not touched. Numbers are meaningless (2 epochs); only check that it runs.
#   bash run_test.sh       log: logs/test_<jobid>.out   (last line should be "TEST DONE")
set -euo pipefail

ABIDE=/data/users4/pyunisov1/abide
LOG=$ABIDE/logs
ACCOUNT=""                          # same as in run.sh
cd "$ABIDE"
mkdir -p "$LOG"
[ -x "$ABIDE/env/bin/python" ] || { echo "no environment: run 'bash setup_env.sh' first. Not submitting." >&2; exit 1; }
rm -rf "$ABIDE/results_test"        # always start clean (finished folds would otherwise be skipped)
ACC=(); [ -n "$ACCOUNT" ] && ACC=(-A "$ACCOUNT")

TID=$(sbatch --parsable "${ACC[@]}" --job-name=abide_test --partition=qTRDGPU --gres=gpu:A40:1 \
      --cpus-per-task=4 --mem=32G --time=01:00:00 \
      --output="$LOG/test_%j.out" --error="$LOG/test_%j.err" job.sbatch test)
echo "Test job: ${TID}   log: $LOG/test_${TID}.out"
