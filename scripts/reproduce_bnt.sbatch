#!/bin/bash
# Submit from the repository root:  sbatch [-p <partition>] [-A <account>] scripts/reproduce_bnt.sbatch
#SBATCH --job-name=bnt-repro
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
PY=${PYTHON:-env/bin/python}
export WANDB_MODE=disabled
# BNT exactly as published: its own entry point, own split, 5 repeats.
cd BrainNetworkTransformer
$PY -m source datasz=100p model=bnt dataset=ABIDE repeat_time=5 preprocess=mixup
