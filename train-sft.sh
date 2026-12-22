#!/bin/bash
#SBATCH --account=def-kfraser
#SBATCH --time=05:59:00
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G

module load python/3.11 gcc opencv arrow
virtualenv --no-download $SLURM_TMPDIR/env
source $SLURM_TMPDIR/env/bin/activate

pip install --no-index --upgrade pip
pip install --no-index -r requirements.txt

python sft.py
#python eval-accuracy.py
