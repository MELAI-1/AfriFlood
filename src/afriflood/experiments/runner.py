"""Config-driven experiment runner.

Usage::

    afriflood-run configs/experiments/synth_main.yaml
    afriflood-run configs/experiments/synth_main.yaml --quick       # smoke test
    afriflood-run configs/experiments/synth_main.yaml seeds=[0,1,2]  # overrides

Every run writes to ``runs/<name>/<timestamp>/``: the resolved config, the
environment, split summaries, per-(protocol, scenario, method, seed, horizon)
metrics with block-bootstrap CIs (``metrics.csv``), paper-ready tables and figures.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from dataclasses import replace
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

import afriflood
from afriflood import baselines, metrics
from afriflood.calibration import enforce_monotone_horizons
from afriflood.datasets.cube import (
    HORIZONS,
    FloodCube,
    FloodTileDataset,
    build_inputs,
    window_labels,
)
from afriflood.datasets.synthetic import describe, make_synthetic_cube
from afriflood.models.hazard import AfriFloodNet
from afriflood.splits import make_split
from afriflood.training import TrainConfig, Trainer

ROOT = Path.cwd()


# ----------------------------------------------------------------------------- config
def _slurm_threads() -> None:
    """Respect the CPU allocation on clusters (SLURM) for torch/BLAS threads."""
    import os

    n = os.environ.get("SLURM_CPUS_PER_TASK")
    if n:
        torch.set_num_threads(int(n))


def load_config(path: str, overrides: list[str], quick: bool) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    if quick:
        _deep_update(cfg, cfg.get("quick", {}))
    for ov in overrides:
        key, val = ov.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = yaml.safe_load(val)
    cfg.pop("quick", None)
    return cfg


def _deep_update(base: dict, upd: dict) -> None:
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v


# ----------------------------------------------------------------------------- data
def get_cube(cfg: dict, log) -> FloodCube:
    dcfg = cfg["data"]
    if dcfg.get("source", "synthetic") != "synthetic":
        return FloodCube.load(dcfg["path"])
    params = {
        k: dcfg[k]
        for k in ("n_days", "size", "seed", "hydrology", "terrain_replicates")
        if k in dcfg
    }
    key = hashlib.sha1(json.dumps(params, sort_keys=True).encode()).hexdigest()[:10]
    cache = ROOT / "data" / "processed" / f"afriflood-synth-{key}.npz"
    if cache.exists():
        log(f"loading cached benchmark {cache.name}")
        return FloodCube.load(cache)
    log(f"generating AfriFlood-Synth {params} ...")
    cube = make_synthetic_cube(**params)
    cube.save(cache)
    return cube


def degrade(
    cube: FloodCube, regions: list[int], days: np.ndarray, frac: float, seed: int
):
    """Stress test: make the rainfall product missing on ``frac`` of test days."""
    if frac <= 0:
        return cube
    rng = np.random.default_rng(seed)
    rain = cube.rain_obs.copy()
    for r in regions:
        drop = days[rng.random(days.size) < frac]
        rain[r, drop] = np.nan
    return replace(cube, rain_obs=rain)


# ----------------------------------------------------------------------------- methods
def build_method(spec: dict, seed: int):
    kind = spec["kind"]
    if kind == "climatology":
        return baselines.Climatology()
    if kind == "persistence":
        return baselines.Persistence()
    if kind in {"gbdt", "logistic"}:
        return baselines.PixelModel(
            "hgb" if kind == "gbdt" else "logreg",
            max_samples=spec.get("max_samples", 300_000),
            seed=seed,
        )
    if kind == "afrifloodnet":
        return AfriFloodNet(**spec.get("model", {}))
    raise ValueError(f"unknown method kind {kind!r}")


def fit_method(spec, method, cube, train_ds, val_ds, cfg, seed, log):
    policy = spec.get("label_policy", "observed")
    if isinstance(method, torch.nn.Module):
        tcfg = TrainConfig(
            **{**cfg.get("train", {}), "label_policy": policy, "seed": seed}
        )
        trainer = Trainer(method, tcfg).fit(train_ds, val_ds, log=log)
        log(f"  temperature={trainer.temperature:.3f}")
        return trainer
    return method.fit(cube, train_ds, policy=policy)


def predict(fitted, cube: FloodCube, region: int, day: int) -> np.ndarray:
    if isinstance(fitted, Trainer):
        rec = None if cube.receiver is None else cube.receiver[region]
        return fitted.predict_proba(build_inputs(cube, region, day), rec)
    return fitted.predict(cube, region, day)


# ----------------------------------------------------------------------------- eval
def collect_targets(cube, index, pixel_masks, block: int = 12):
    H, W = cube.shape
    bx = -(-W // block)
    sblock = (np.arange(H)[:, None] // block) * bx + (np.arange(W)[None, :] // block)
    out = {"y_true": [], "y_obs": [], "m_obs": [], "blocks": [], "sel": []}
    for region, day in index:
        lab = window_labels(cube, region, day)
        pm = pixel_masks.get(region, np.ones((H, W), bool)).ravel()
        for k in ("y_true", "y_obs", "m_obs"):
            out[k].append(lab[k].reshape(len(HORIZONS), -1)[:, pm].astype(np.float32))
        out["blocks"].append(region * 10_000 + (day // 7) * 100 + sblock.ravel()[pm])
        out["sel"].append(pm)
    return {
        k: (np.concatenate(v, axis=-1) if k != "sel" else v) for k, v in out.items()
    }


def evaluate(p, tg, n_boot, max_boot, seed) -> list[dict]:
    rows = []
    rng = np.random.default_rng(seed)
    for i, h in enumerate(HORIZONS):
        for target in ("observed", "oracle"):
            if target == "observed":
                keep = tg["m_obs"][i] > 0
                y = tg["y_obs"][i][keep]
            else:
                keep = np.ones_like(tg["y_true"][i], bool)
                y = tg["y_true"][i]
            pp, bb = p[i][keep], tg["blocks"][keep]
            row = {
                "horizon": h,
                "target": target,
                "n": int(y.size),
                "base_rate": float(y.mean()),
            }
            for name, fn in metrics.METRICS.items():
                row[name] = fn(pp, y)
            sub = rng.choice(y.size, min(max_boot, y.size), replace=False)
            for name in ("pr_auc", "bss"):
                _, lo, hi = metrics.block_bootstrap(
                    metrics.METRICS[name],
                    pp[sub],
                    y[sub],
                    bb[sub],
                    n_boot=n_boot,
                    seed=seed,
                )
                row[f"{name}_lo"], row[f"{name}_hi"] = lo, hi
            rows.append(row)
    return rows


# ----------------------------------------------------------------------------- main
def run(cfg: dict) -> Path:
    import os

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    if os.environ.get("SLURM_JOB_ID"):  # unique dir per (array) job
        # array tasks each get their own SLURM_JOB_ID; name dirs after the parent
        # array id so `*-j<ARRAY_ID>_*` collects every task of one submission
        job = os.environ.get("SLURM_ARRAY_JOB_ID") or os.environ["SLURM_JOB_ID"]
        stamp += f"-j{job}"
        if os.environ.get("SLURM_ARRAY_TASK_ID"):
            stamp += f"_{os.environ['SLURM_ARRAY_TASK_ID']}"
    out = ROOT / "runs" / cfg["name"] / stamp
    (out / "figures").mkdir(parents=True, exist_ok=True)
    log_file = (out / "log.txt").open("w")

    def log(msg: str) -> None:
        print(msg, flush=True)
        log_file.write(msg + "\n")
        log_file.flush()

    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    env = {
        "afriflood": afriflood.__version__,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
        "started": stamp,
    }
    (out / "environment.json").write_text(json.dumps(env, indent=2))

    cube = get_cube(cfg, log)
    (out / "data_summary.json").write_text(json.dumps(describe(cube), indent=2))
    eval_cfg = cfg.get("eval", {})
    rows: list[dict] = []
    curves: dict = {}
    t_start = time.time()

    only = cfg.get("only_protocols")
    only_methods = cfg.get("only_methods")
    for proto in cfg["protocols"]:
        if only and proto["name"] not in only:
            continue
        split = make_split(
            cube,
            proto["protocol"],
            test_regions=proto.get("test_regions"),
            train_fraction=proto.get("train_fraction", 1.0),
            seed=cfg.get("split_seed", 0),
        )
        pname = proto["name"]
        log(f"\n=== protocol {pname}: {split.summary()}")
        train_ds = FloodTileDataset(cube, split.train, split.train_pixels)
        val_ds = FloodTileDataset(cube, split.val, split.train_pixels)
        test_regions = sorted({r for r, _ in split.test})
        test_days = np.array(sorted({d for _, d in split.test}))
        targets = collect_targets(cube, split.test, split.test_pixels)

        for spec in cfg["methods"]:
            seeds = cfg["seeds"] if spec["kind"] in {"afrifloodnet", "gbdt"} else [0]
            if spec["name"] in proto.get("skip_methods", []):
                continue
            if only_methods and spec["name"] not in only_methods:
                continue
            for seed in seeds:
                t0 = time.time()
                log(f"- {spec['name']} (seed {seed})")
                torch.manual_seed(seed)
                fitted = fit_method(
                    spec,
                    build_method(spec, seed),
                    cube,
                    train_ds,
                    val_ds,
                    cfg,
                    seed,
                    log,
                )
                for scen in cfg.get(
                    "scenarios", [{"name": "nominal", "rain_missing": 0.0}]
                ):
                    if scen["name"] != "nominal" and not proto.get("stress", True):
                        continue
                    ecube = degrade(
                        cube, test_regions, test_days, scen["rain_missing"], seed
                    )
                    preds = []
                    for (region, day), sel in zip(
                        split.test, targets["sel"], strict=True
                    ):
                        p = predict(fitted, ecube, region, day).reshape(
                            len(HORIZONS), -1
                        )
                        preds.append(p[:, sel])
                    P = enforce_monotone_horizons(np.concatenate(preds, axis=1), axis=0)
                    for r in evaluate(
                        P,
                        targets,
                        eval_cfg.get("n_boot", 200),
                        eval_cfg.get("max_boot_samples", 300_000),
                        seed,
                    ):
                        rows.append(
                            {
                                "protocol": pname,
                                "scenario": scen["name"],
                                "method": spec["name"],
                                "seed": seed,
                                **r,
                            }
                        )
                    if seed == seeds[0] and scen["name"] == "nominal":
                        i3 = HORIZONS.index(3)
                        keep = targets["m_obs"][i3] > 0
                        curves[(pname, spec["name"])] = {
                            "observed": metrics.reliability_curve(
                                P[i3][keep], targets["y_obs"][i3][keep]
                            ),
                            "oracle": metrics.reliability_curve(
                                P[i3], targets["y_true"][i3]
                            ),
                        }
                    del preds, P
                log(f"  done in {time.time() - t0:.0f}s")
                _flush(rows, out)

    log(f"\nTotal time {(time.time() - t_start) / 60:.1f} min")
    from afriflood.experiments import report

    report.write_all(out, rows, curves, cfg)
    log(f"results -> {out}")
    log_file.close()
    return out


def _flush(rows: list[dict], out: Path) -> None:
    import csv

    if not rows:
        return
    with (out / "metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run an AfriFlood experiment")
    ap.add_argument("config")
    ap.add_argument("overrides", nargs="*", help="key=value (dotted keys)")
    ap.add_argument(
        "--quick", action="store_true", help="apply the config's quick block"
    )
    args = ap.parse_args(argv)
    _slurm_threads()
    run(load_config(args.config, args.overrides, args.quick))


if __name__ == "__main__":
    main()
