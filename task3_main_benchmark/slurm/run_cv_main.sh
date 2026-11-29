#!/bin/bash
#SBATCH -A trends396s109
#SBATCH -p qTRDGPU
#SBATCH --gres=gpu:A40:1
#SBATCH --job-name=cv-main
#SBATCH --output=/home/users/hdemirhan1/Projects/logs/cv-main-%A_%a.out
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --array=0-25%8
module load miniconda3
export WANDB_MODE=disabled
cd ~/Projects/abide/code
VARIANTS=(bnt lam mu both brainnetcnn)
ID=$SLURM_ARRAY_TASK_ID
if [ "$ID" -eq 25 ]; then
  echo "task $ID -> logreg, all folds"
  python run_cv.py --variant logreg
else
  V=${VARIANTS[$((ID / 5))]}
  A=$(( (ID % 5) * 10 )); B=$(( A + 9 ))
  echo "task $ID -> variant $V folds $A-$B"
  python run_cv.py --variant $V --fold-ids $A-$B
fi
