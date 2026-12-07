#!/bin/bash
# Submit from the repository root:  sbatch [-p <partition>] [-A <account>] scripts/benchmark.sbatch
#SBATCH --job-name=benchmark
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --array=0-25%8
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
PY=${PYTHON:-env/bin/python}
export WANDB_MODE=disabled
# Nested-CV benchmark: 5 deep models x 5 blocks of 10 folds (array tasks 0-24) + logistic regression (array task 25).
VARIANTS=(bnt lam mu both brainnetcnn)
ID=$SLURM_ARRAY_TASK_ID
if [ "$ID" -eq 25 ]; then
  echo "array task $ID -> logreg, all folds"
  $PY code/run_cv.py --variant logreg
else
  V=${VARIANTS[$((ID / 5))]}
  A=$(( (ID % 5) * 10 )); B=$(( A + 9 ))
  echo "array task $ID -> variant $V folds $A-$B"
  $PY code/run_cv.py --variant $V --fold-ids $A-$B
fi
# afterwards (CPU, seconds):  env/bin/python code/summarize_cv.py
