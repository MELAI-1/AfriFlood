#!/bin/bash
# One-time setup of the AfriFlood environment on Narval (Calcul Québec).
# Run on a LOGIN node (they have internet; compute nodes do not):
#     bash cluster/narval/setup_env.sh
set -euo pipefail

ACCOUNT=${ACCOUNT:?export ACCOUNT=<your allocation, e.g. def-yourpi>}
CODE_DIR=${CODE_DIR:-$HOME/projects/$ACCOUNT/$USER/AfriFlood}
VENV=${VENV:-$HOME/venvs/afriflood}
WORK=${WORK:-$SCRATCH/afriflood}   # data cache + runs (scratch: fast, purged after ~60 days)

module load StdEnv/2023 python/3.11

if [ ! -d "$VENV" ]; then
  virtualenv --no-download "$VENV"
fi
source "$VENV/bin/activate"
pip install --no-index --upgrade pip
# Alliance wheelhouse builds (optimised for the cluster, no internet needed)
pip install --no-index torch numpy scipy scikit-learn matplotlib pyyaml pandas pytest
# AfriFlood itself, without the API/dashboard dependencies
pip install --no-deps -e "$CODE_DIR"

python -c "import afriflood, torch; print('afriflood', afriflood.__version__, '| torch', torch.__version__)"
(cd "$CODE_DIR" && python -m pytest -q -p no:cacheprovider tests/test_library.py)

# Pre-generate the benchmark once so array jobs share the cached cube.
mkdir -p "$WORK"
cd "$WORK"
python - <<EOF
from afriflood.experiments.runner import get_cube, load_config
cfg = load_config("$CODE_DIR/configs/experiments/synth_main.yaml", [], quick=False)
cube = get_cube(cfg, print)
print("cube", cube.rain_obs.shape, "regions", cube.region_names)
EOF

echo
echo "Environment ready. Submit the experiment with:"
echo "  sbatch --account=$ACCOUNT $CODE_DIR/cluster/narval/run_synth.sbatch"
