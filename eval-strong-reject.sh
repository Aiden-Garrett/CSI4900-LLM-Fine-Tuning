#!/bin/bash
#SBATCH --account=def-kfraser
#SBATCH --time=00:40:00
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=32G
## SBATCH --array=0-5

#LEARNING_RATES=("0.0001" "1e-05" "1e-06")
#RANKS=(8 16 32)
#
#N_RANKS=3
#RATE=${LEARNING_RATES[$((SLURM_ARRAY_TASK_ID / N_RANKS))]}
#RANK=${RANKS[$((SLURM_ARRAY_TASK_ID % N_RANKS))]}

#STEPS=(467 934 1401 1868 2335 2802)
#STEP=${STEPS[$SLURM_ARRAY_TASK_ID]}


#path=$SCRATCH/sft-lora-$RATE-$RANK-original-ds/checkpoint-934-merged/
#path=$SCRATCH/Qwen2.5-1.5b-GRPO-DEC-6/checkpoint-$STEP

module load python/3.11 gcc opencv arrow cuda/12.9
source ~/envs/inspect/bin/activate
export HF_HOME=$SCRATCH/hf_cache
#export HF_TOKEN=

#python eval-strong-reject.py --model "$path"
python eval-strong-reject.py --model "Qwen/Qwen2.5-1.5B-Instruct"