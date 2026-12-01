#!/bin/bash
# AfriFlood-Synth main experiment on Narval: one array task per (protocol, seed).
#     sbatch --account=<account> cluster/narval/run_synth.sbatch
# Merge afterwards (login node):
#     afriflood-report $SCRATCH/afriflood/runs/synth_main/*-j<JOBID>_* --out $SCRATCH/afriflood/report
#SBATCH --job-name=afriflood-synth
#SBATCH --array=0-8                 # 3 protocols x 3 seeds
#SBATCH --gpus-per-node=a100:1      # the model is small: a MIG slice also works and queues faster
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
# Slurm reports the GPU/CPU sub-account (e.g. <account>_gpu); folders use the base name.
ACCOUNT=${SLURM_JOB_ACCOUNT:?submit with sbatch --account=<account>}
ACCOUNT=${ACCOUNT%_gpu}
ACCOUNT=${ACCOUNT%_cpu}
CODE_DIR=${CODE_DIR:-$HOME/projects/$ACCOUNT/$USER/AfriFlood}
VENV=${VENV:-$HOME/venvs/afriflood}
WORK=${WORK:-$SCRATCH/afriflood}
CONFIG=${CONFIG:-$CODE_DIR/configs/experiments/synth_main.yaml}

module load StdEnv/2023 python/3.11
source "$VENV/bin/activate"
export PYTHONUNBUFFERED=1  # live logs in the .out file

PROTOCOLS=(temporal lro_cameroon spatial_blocks)
# Override the seeds with SEEDS_LIST and size the array to match, e.g. 7 seeds:
#   sbatch --account=<account> --array=0-20 --export=ALL,SEEDS_LIST="3 4 5 6 7 8 9" ...
read -ra SEEDS <<< "${SEEDS_LIST:-0 1 2}"
N=${#SEEDS[@]}
P=${PROTOCOLS[$((SLURM_ARRAY_TASK_ID / N))]}
S=${SEEDS[$((SLURM_ARRAY_TASK_ID % N))]}

echo "task $SLURM_ARRAY_TASK_ID: protocol=$P seed=$S on $(hostname)"
nvidia-smi --query-gpu=name,memory.total --format=csv || true

cd "$WORK"
afriflood-run "$CONFIG" "only_protocols=[$P]" "seeds=[$S]" train.num_workers=4 ${EXTRA_ARGS:-}
