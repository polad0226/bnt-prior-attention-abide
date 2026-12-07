#!/bin/bash
# Submit from the repository root:  sbatch [-p <partition>] [-A <account>] scripts/prior_smoke.sbatch
#SBATCH --job-name=prior-smoke
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
PY=${PYTHON:-env/bin/python}
export WANDB_MODE=disabled
# 20-epoch run of PriorBNT through BNT's own entry point (checks the model end to end).
cd BrainNetworkTransformer
$PY -m source datasz=100p model=bnt_prior optimizer=adam_prior dataset=ABIDE repeat_time=1 preprocess=mixup training.epochs=20
