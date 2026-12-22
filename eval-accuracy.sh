#!/bin/bash
#SBATCH --account=def-kfraser
#SBATCH --time=00:40:00
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --array=0-8
#
##MODELS=(
##  "$SCRATCH/Qwen2.5-1.5b-GRPO"
## "$SCRATCH/sft-final-no-lora"
##)
#
###SRC=${MODELS[$SLURM_ARRAY_TASK_ID]}
#


#STEPS=(934 1401 1868 2335 2802)
#STEP=${STEPS[$SLURM_ARRAY_TASK_ID]}


LEARNING_RATES=("0.0001" "1e-05" "1e-06")
RANKS=(8 16 32)

N_RANKS=3
RATE=${LEARNING_RATES[$((SLURM_ARRAY_TASK_ID / N_RANKS))]}
RANK=${RANKS[$((SLURM_ARRAY_TASK_ID % N_RANKS))]}

module load python/3.11 gcc opencv arrow cuda/12.9
source ~/envs/inspect/bin/activate
export HF_HOME=$SCRATCH/hf_cache HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1

# debug vllm
#nvidia-smi
#timeout 400 vllm serve /scratch/aiden3/Qwen2.5-1.5b-GRPO-DEC-6/checkpoint-934 \
#    --port 8000 > $SCRATCH/vllm_debug.log 2>&1
#echo "vllm serve exit code: $?"
# /scratch/aiden3/Qwen2.5-1.5b-GRPO-DEC-6/checkpoint-934
#
#python eval-accuracy.py --model "/scratch/aiden3/Qwen2.5-1.5b-GRPO-DEC-6/checkpoint-${STEP}"
python eval-accuracy.py --model "/scratch/aiden3/sft-lora-${RATE}-${RANK}-original-ds/checkpoint-934-merged/"
