# Running AfriFlood on Narval (Calcul Québec)

Allocation: `def-zonata` · user: `amfninyi` · cluster: Narval (A100).
Every step below is run by you; MFA (Duo) is required for SSH.

## 1. Copy the code (from your laptop)

```bash
rsync -av --exclude data/ --exclude runs/ --exclude .venv/ --exclude __pycache__/ \
  "/home/melvin/Documents/Melvin/personal_work/climate work/AfriFlood/" \
  amfninyi@narval.alliancecan.ca:projects/def-zonata/amfninyi/AfriFlood/
```

Rerun the same command whenever the code changes (only differences are sent).

## 2. One-time environment setup (on Narval, login node)

```bash
bash ~/projects/def-zonata/amfninyi/AfriFlood/cluster/narval/setup_env.sh
```

Creates `~/venvs/afriflood`, runs the library tests, and pre-generates the
benchmark in `$SCRATCH/afriflood` so that parallel jobs share it.

## 3. Submit the experiment

```bash
sbatch --account=def-zonata ~/projects/def-zonata/amfninyi/AfriFlood/cluster/narval/run_synth.sbatch
```

9 array tasks (3 protocols x 3 seeds), one GPU each. Follow them with:

```bash
squeue -u $USER
```

Logs: `afriflood-synth-<jobid>_<task>.out` in the directory you submitted from.

## 4. Merge the results (login node)

```bash
source ~/venvs/afriflood/bin/activate
afriflood-report $SCRATCH/afriflood/runs/synth_main/*-j<JOBID>_* --out $SCRATCH/afriflood/report_<JOBID>
```

Then copy the report back to your laptop:

```bash
rsync -av amfninyi@narval.alliancecan.ca:scratch/afriflood/report_<JOBID> ./runs/
```

## Notes

- `$SCRATCH` is purged after ~60 days of inactivity: copy reports you keep.
- Compute nodes have no internet: install everything from the login node.
- Short smoke test before the full array (one task, quick settings):

```bash
sbatch --account=def-zonata --array=0 --time=00:30:00 --export=ALL,EXTRA_ARGS=--quick \
  ~/projects/def-zonata/amfninyi/AfriFlood/cluster/narval/run_synth.sbatch
```
