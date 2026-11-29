#!/bin/bash
#SBATCH --job-name=bnt-repro
#SBATCH -A trends396s109
#SBATCH -p qTRDGPU
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out

module load miniconda3
export WANDB_MODE=disabled
cd ~/Projects/BrainNetworkTransformer
python -m source datasz=100p model=bnt dataset=ABIDE repeat_time=5 preprocess=mixup
