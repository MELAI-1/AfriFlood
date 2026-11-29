#!/bin/bash
# Pre-registered H3 on the real Bénoué cube (S1- vs S2-trained, 3 seeds + logistic).
#     sbatch --account=<account> cluster/narval/run_h3.sbatch
# Needs $WORK/data/processed/benoue-real-{s1,s2}.{npz,json} (copy them from the laptop).
# Results: $WORK/runs/h3_benoue/h3.{md,json}
#SBATCH --job-name=afriflood-h3
#SBATCH --gpus-per-node=a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=%x-%j.out

set -euo pipefail
ACCOUNT=${SLURM_JOB_ACCOUNT:?submit with sbatch --account=<account>}
ACCOUNT=${ACCOUNT%_gpu}
ACCOUNT=${ACCOUNT%_cpu}
CODE_DIR=${CODE_DIR:-$HOME/projects/$ACCOUNT/$USER/AfriFlood}
VENV=${VENV:-$HOME/venvs/afriflood}
WORK=${WORK:-$SCRATCH/afriflood}

module load StdEnv/2023 python/3.11
source "$VENV/bin/activate"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

cd "$WORK"
python -u "$CODE_DIR/scripts/run_h3.py"
