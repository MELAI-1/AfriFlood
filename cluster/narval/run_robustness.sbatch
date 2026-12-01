#!/bin/bash
# Threshold-robustness sweep: one array task per basin, CPU only, resumable.
#     sbatch --account=<account> cluster/narval/run_robustness.sbatch
# Needs $WORK/data/raw/ee/<basin>/ (copy with `make narval-sync-data`).
# Results: $WORK/runs/robustness/<basin>.jsonl; summarise with scripts/robustness_summary.py
#SBATCH --job-name=afriflood-robust
#SBATCH --array=0-9
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=%x-%A_%a.out

set -euo pipefail
ACCOUNT=${SLURM_JOB_ACCOUNT:?submit with sbatch --account=<account>}
ACCOUNT=${ACCOUNT%_cpu}
CODE_DIR=${CODE_DIR:-$HOME/projects/$ACCOUNT/$USER/AfriFlood}
VENV=${VENV:-$HOME/venvs/afriflood}
WORK=${WORK:-$SCRATCH/afriflood}

module load StdEnv/2023 python/3.11
source "$VENV/bin/activate"
export PYTHONUNBUFFERED=1

BASINS=(benoue logone niger_niamey inner_niger_delta sudd ubangi tana shabelle shire okavango)
B=${BASINS[$SLURM_ARRAY_TASK_ID]}
echo "task $SLURM_ARRAY_TASK_ID: basin=$B on $(hostname)"
cd "$WORK"
python "$CODE_DIR/scripts/robustness_sweep.py" --basin "$B"
