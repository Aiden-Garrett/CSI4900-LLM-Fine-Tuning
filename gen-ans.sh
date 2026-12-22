#!/bin/bash
#SBATCH --account=def-kfraser
#SBATCH --time=06:59:00
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G

module load python/3.11 gcc opencv arrow cuda/12.9
source ~/envs/inspect/bin/activate

export HF_HOME="$SCRATCH/hf_cache"
export INSPECT_DISPLAY=plain
export HF_TOKEN=

# python -u merge-lora.py
python generate-answers.py
