#!/bin/bash
#SBATCH -A trends396s109
#SBATCH -p qTRDGPU
#SBATCH --gres=gpu:A40:1
#SBATCH --job-name=bnt-split
#SBATCH --output=/home/users/hdemirhan1/Projects/logs/bnt-split-%j.out
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
module load miniconda3
export WANDB_MODE=disabled
cd ~/Projects/abide/code
python run_cv.py --variant bnt --folds ~/Projects/abide/folds/bnt_split.json --out ~/Projects/abide/results/bnt_split
