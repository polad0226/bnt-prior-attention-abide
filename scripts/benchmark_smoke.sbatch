#!/bin/bash
# Submit from the repository root:  sbatch [-p <partition>] [-A <account>] scripts/benchmark_smoke.sbatch
#SBATCH --job-name=benchmark-smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
PY=${PYTHON:-env/bin/python}
export WANDB_MODE=disabled
# 1 fold, 5 epochs per model: checks that the benchmark code runs.
OUT=results_test/benchmark
for v in bnt both brainnetcnn; do
  $PY code/run_cv.py --variant $v --limit-folds 1 --epochs 5 --out $OUT --overwrite || echo "FAILED $v"
done
$PY code/run_cv.py --variant logreg --limit-folds 1 --out $OUT --overwrite || echo "FAILED logreg"
