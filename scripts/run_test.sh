#!/bin/bash
# Smoke test of the pipeline (~10 min on one GPU): every code path with 2 epochs instead of 200 and
# 2-4 folds per task -> results_test/ (fold files, summaries, tables/, figures/, RESULTS.md).
# Real results/ are not touched. Numbers are meaningless (2 epochs); only check that it runs.
#   bash scripts/run_test.sh   log: logs/test_<jobid>.out   (last line should be "TEST DONE")
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # repository root
LOG=$ROOT/logs
GPU_PART=${GPU_PART:-gpu}; GPU_GRES=${GPU_GRES:-gpu:1}; ACCOUNT=${ACCOUNT:-}   # as in run.sh
cd "$ROOT"
mkdir -p "$LOG"
[ -x "$ROOT/env/bin/python" ] || { echo "no environment: run 'bash scripts/setup_env.sh' first. Not submitting." >&2; exit 1; }
rm -rf "$ROOT/results_test"        # always start clean (finished folds would otherwise be skipped)
ACC=(); [ -n "$ACCOUNT" ] && ACC=(-A "$ACCOUNT")

TID=$(sbatch --parsable "${ACC[@]}" --job-name=abide_test --partition=$GPU_PART --gres=$GPU_GRES \
      --cpus-per-task=4 --mem=32G --time=01:00:00 \
      --output="$LOG/test_%j.out" --error="$LOG/test_%j.err" scripts/job.sbatch test)
echo "Test job: ${TID}   log: $LOG/test_${TID}.out"
