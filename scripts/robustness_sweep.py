"""Sensitivity of the label-bias findings to every labelling threshold.

    python scripts/robustness_sweep.py --basin benoue            # full grid
    python scripts/robustness_sweep.py --basin benoue --limit 2  # quick check

For one basin, re-runs the S1-vs-S2 comparison over a grid of thresholds:
- ``min_excess``: water above permanent water;
- ``min_obs_frac``: share of the cell seen;
- ``hand_max``: height above drainage;
- ``max_false_alarm``: the S1-only screen.

It appends one JSON line per setting to ``runs/robustness/<basin>.jsonl``. The
sweep is resumable: settings already present are skipped. Settings are
independent, so on a cluster each basin is one array task
(cluster/narval/run_robustness.sbatch).
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

from afriflood.datasets.real import build_real_cube, load_raw
from afriflood.experiments.label_bias import compare_sensors

GRID = {
    "min_excess": [0.05, 0.1, 0.2],
    "min_obs_frac": [0.3, 0.5, 0.7],
    "hand_max": [10.0, 15.0, 25.0],
    "max_false_alarm": [0.005, 0.01, 0.02],
}
DEFAULT = {
    "min_excess": 0.1,
    "min_obs_frac": 0.5,
    "hand_max": 15.0,
    "max_false_alarm": 0.01,
}


def summarise(res: dict) -> dict:
    """The headline statistics of one comparison (same definitions as the paper)."""

    def miss(stratum):
        return next(
            r
            for r in res["optical_miss_of_s1_floods"]["+-1d"]
            if r["stratum"] == stratum
        )

    obs2 = {r["rain3"]: r["p_observed"] for r in res["p_observed_vs_rain"]["s2"]}
    pa = res["paired_agreement"]["wet"]
    w = res.get("window7_wet_season", {})
    s2_ok = sum(m not in res["unreliable_months"]["s2"] for m in res["wet_months"]) >= 3
    return {
        "s2_obs_dry": obs2["<1 mm"],
        "s2_obs_heavy": obs2[">=20 mm"],
        "s1_reference_valid": res["s1_reference_valid"],
        "agreement": pa["s2_recall_of_s1"],
        "n_pairs": pa["n_date_pairs"],
        "miss_dry": miss("<1 mm")["s2_unobserved"],
        "miss_heavy": miss(">=20 mm")["s2_unobserved"],
        "n_s1_flood_heavy": miss(">=20 mm")["s1_flood_cell_days"],
        "naive_fn": w.get("naive_s2_false_negative") if s2_ok else None,
        "s2_detection_valid": s2_ok,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--basin", required=True)
    ap.add_argument("--raw", default="data/raw/ee")
    ap.add_argument("--out", default="runs/robustness")
    ap.add_argument("--limit", type=int, default=0, help="only the first N settings")
    args = ap.parse_args()

    out = Path(args.out) / f"{args.basin}.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {
            json.dumps(json.loads(line)["setting"], sort_keys=True)
            for line in out.read_text().splitlines()
            if line.strip()
        }
    keys = list(GRID)
    settings = [
        dict(zip(keys, v, strict=True)) for v in itertools.product(*GRID.values())
    ]
    # the paper's setting first, so a partial run already contains the reference
    settings.sort(key=lambda s: s != DEFAULT)
    if args.limit:
        settings = settings[: args.limit]

    raw = load_raw(Path(args.raw) / args.basin)
    for i, st in enumerate(settings):
        key = json.dumps(st, sort_keys=True)
        if key in done:
            continue
        t = time.time()
        lab = {k: st[k] for k in ("min_excess", "min_obs_frac", "hand_max")}
        cubes = {
            s: build_real_cube(
                raw, sensor=s, max_false_alarm=st["max_false_alarm"], **lab
            )
            for s in ("s1", "s2")
        }
        res = compare_sensors(
            raw, cubes=cubes, max_false_alarm=st["max_false_alarm"], **lab
        )
        row = {
            "basin": args.basin,
            "setting": st,
            "is_default": st == DEFAULT,
            **summarise(res),
        }
        with out.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{i + 1}/{len(settings)}] {key} ({time.time() - t:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
