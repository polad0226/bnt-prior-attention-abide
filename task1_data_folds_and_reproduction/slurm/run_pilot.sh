#!/bin/bash
#SBATCH --job-name=bnt-pilot
#SBATCH -A trends396s109
#SBATCH -p qTRDGPU
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out

module load miniconda3
export WANDB_MODE=disabled
nvidia-smi
cd ~/Projects/BrainNetworkTransformer
python -m source datasz=100p model=bnt dataset=ABIDE repeat_time=1 preprocess=mixup
