#!/bin/bash
# Submit from the repository root:  sbatch [-p <partition>] [-A <account>] scripts/split_sensitivity.sbatch
#SBATCH --job-name=bnt-splits
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
PY=${PYTHON:-env/bin/python}
export WANDB_MODE=disabled
# BNT on its own split (5 seeds) and on 20 other splits made with the same recipe.
$PY code/run_cv.py --variant bnt --folds folds/bnt_split.json     --out results/reproduction/bnt_split
$PY code/run_cv.py --variant bnt --folds folds/random_splits.json --out results/reproduction/random_splits
