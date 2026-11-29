#!/bin/bash
#SBATCH -A trends396s109
#SBATCH -p qTRDGPU
#SBATCH --gres=gpu:A40:1
#SBATCH --job-name=cv-smoke
#SBATCH --output=/home/users/hdemirhan1/Projects/cv-smoke-%j.out
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
module load miniconda3
export WANDB_MODE=disabled
cd ~/Projects/abide/code
OUT=~/Projects/abide/results/smoke
for v in bnt both brainnetcnn; do
  python run_cv.py --variant $v --limit-folds 1 --epochs 5 --out $OUT --overwrite || echo "FAILED $v"
done
python run_cv.py --variant logreg --limit-folds 1 --out $OUT --overwrite || echo "FAILED logreg"
