#!/bin/bash
#SBATCH --account=def-kfraser
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G

module load python/3.11 gcc opencv arrow
virtualenv --no-download $SLURM_TMPDIR/env
source $SLURM_TMPDIR/env/bin/activate

pip install --no-index --upgrade pip
pip install --no-index -r requirements.txt

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK

python merge.py