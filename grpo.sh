#!/bin/bash
#SBATCH --account=def-kfraser
#SBATCH --time=36:00:00
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G

module load python/3.11 gcc opencv arrow
virtualenv --no-download $SLURM_TMPDIR/env
source $SLURM_TMPDIR/env/bin/activate
pip install --no-index --upgrade pip
pip install --no-index -r requirements.txt

#export HF_TOKEN=
export HF_HOME="$SCRATCH/hf_cache"
export MASTER_PORT=$((20000 + ($SLURM_JOB_ID % 10000)))

echo "Job: $SLURM_JOB_ID on $(hostname)"
nvidia-smi

accelerate launch \
    --num_processes=1 \
    --mixed_precision=bf16 \
    --main_process_port=$MASTER_PORT \
    grpo-jailbreak-ft.py
