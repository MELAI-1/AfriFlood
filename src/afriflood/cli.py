"""``afriflood``: one command for the whole tool.

afriflood demo                      # synthetic basin, trained model, web app (no account needed)
afriflood doctor                    # what is installed, found and ready
afriflood basins                    # basins on disk and their status
afriflood extract --basin benoue --project <gcp-project>   # Earth Engine (needs the [ee] extra)
afriflood build   --basin benoue    # raw extraction -> FloodCubes (S1 and S2 labels)
afriflood train   --basin benoue    # AfriFlood-Net ensemble for the web app
afriflood forecast --basin benoue --date 2024-08-15 [--out forecast.json]
afriflood serve                     # web app + REST API on http://127.0.0.1:8000
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

from afriflood import __version__

DEMO_ID = "demo_synthetic"


def _settings(args):
    from afriflood.service.store import Settings

    d = Settings.from_env()
    return Settings(
        data_dir=Path(args.data or d.data_dir),
        cache_dir=Path(args.cache or d.cache_dir),
        model_dir=Path(args.models or d.model_dir),
        summary_path=d.summary_path,
    )


def _store(args):
    from afriflood.service.store import BasinStore

    return BasinStore(_settings(args))


def _scripts_dir() -> Path:
    d = Path(__file__).resolve().parents[2] / "scripts"
    if not d.is_dir():
        sys.exit(
            "this command needs a source checkout of AfriFlood (scripts/ not found)"
        )
    return d


# ----------------------------------------------------------------------------- commands
def cmd_doctor(args) -> int:
    import platform

    import numpy
    import torch

    ok = "\033[32m✓\033[0m"
    no = "\033[33m–\033[0m"
    print(
        f"AfriFlood {__version__} · Python {platform.python_version()} · NumPy {numpy.__version__}"
    )
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"{ok} PyTorch {torch.__version__} ({dev})")
    try:
        import ee  # noqa: F401

        print(f"{ok} earthengine-api installed (afriflood extract available)")
    except ImportError:
        print(
            f"{no} earthengine-api missing: pip install 'afriflood[ee]' to extract real data"
        )
    s = _settings(args)
    store = _store(args)
    basins = store.available()
    print(f"{ok if basins else no} {len(basins)} basin(s) in {s.data_dir}")
    models = [b for b in basins if (s.model_dir / b / "model.pt").exists()]
    print(
        f"{ok if models else no} {len(models)} trained model(s) in {s.model_dir}: {', '.join(models) or '-'}"
    )
    print(
        f"{ok if s.summary_path.exists() else no} label-bias summary: {s.summary_path}"
    )
    if not basins:
        print("\nNo data yet. Try:  afriflood demo")
    return 0


def cmd_basins(args) -> int:
    store = _store(args)
    s = store.settings
    rows = []
    for b in store.available():
        d = store.describe(b)
        cached = (s.cache_dir / b / "meta.json").exists()
        model = (s.model_dir / b / "model.pt").exists()
        rows.append(
            (
                b,
                d["name"],
                d["tier"],
                "yes" if cached else "no",
                "yes" if model else "no",
            )
        )
    if not rows:
        print("no basins found; run `afriflood demo` or `afriflood build --basin <id>`")
        return 0
    head = ("id", "name", "radar tier", "prepared", "model")
    w = [max(len(str(r[i])) for r in [head, *rows]) for i in range(5)]
    for r in [head, *rows]:
        print("  ".join(str(v).ljust(w[i]) for i, v in enumerate(r)))
    return 0


def cmd_prepare(args) -> int:
    store = _store(args)
    ids = store.available() if args.all else [args.basin]
    for b in ids:
        t = time.time()
        store.prepare(b, force=args.force)
        print(f"{b}: ready ({time.time() - t:.1f}s)")
    return 0


def cmd_extract(args) -> int:
    bbox = ["--bbox", *map(str, args.bbox), "--res", str(args.res)] if args.bbox else []
    cmd = [
        sys.executable,
        str(_scripts_dir() / "extract_ee.py"),
        "--project",
        args.project,
        "--region",
        args.basin,
        "--start-year",
        str(args.start_year),
        "--end-year",
        str(args.end_year),
        *bbox,
    ]
    return subprocess.call(cmd)


def cmd_import(args) -> int:
    import re

    from afriflood.datasets.byod import (
        ImportFormatError,
        build_basin,
        import_user_data,
        read_user_file,
        write_example,
    )

    if args.example:
        path = write_example(args.example)
        print(
            f"wrote {path}: a valid input file (synthetic values) to copy the format from"
        )
        print("variables:", ", ".join(sorted(np.load(path).files)))
        return 0
    if not args.basin or not args.file:
        sys.exit("give --basin and --file (or --example PATH to see the format)")
    if not re.fullmatch(r"[a-z0-9_]{2,40}", args.basin):
        sys.exit("--basin must be 2-40 lowercase letters, digits or _")
    s = _settings(args)
    try:
        raw = import_user_data(
            read_user_file(args.file), args.basin, args.raw, name=args.name
        )
    except ImportFormatError as error:
        sys.exit(f"cannot import {args.file}: {error}")
    built = build_basin(raw, s.data_dir, args.basin, name=args.name)
    _store(args).prepare(args.basin, force=True)
    print(f"{args.basin}: label sources {', '.join(built)}; ready in the web app")
    print(f"next:  afriflood train --basin {args.basin}   then   afriflood serve")
    return 0


def cmd_build(args) -> int:
    return subprocess.call(
        [
            sys.executable,
            str(_scripts_dir() / "build_real_cube.py"),
            "--region",
            args.basin,
        ]
    )


def cmd_train(args) -> int:
    from afriflood.service.model import train_basin

    store = _store(args)
    tier = store.describe(args.basin)["tier"]
    if tier == "excluded" and not args.force:
        sys.exit(
            f"{args.basin}: radar labels are unreliable here (tier 'excluded'); "
            "a model trained on them would mislead. Use --force to train anyway."
        )
    basin = store.get(args.basin)
    print(
        f"training {args.basin} on {args.sensor.upper()} labels, seeds {args.seeds}, "
        f"{args.epochs} epochs (stride {args.stride})",
        flush=True,
    )
    card = train_basin(
        basin,
        store.settings.model_dir / args.basin,
        sensor=args.sensor,
        seeds=tuple(args.seeds),
        epochs=args.epochs,
        stride=args.stride,
        history=not args.no_history,
        log=lambda m: print(m, flush=True),
    )
    span = f"test {card.test_period[0]}..{card.test_period[1]}"
    print(f"done in {card.train_seconds / 60:.1f} min · {span}")
    _print_scores(card.test_metrics)
    print(f"model: {store.settings.model_dir / args.basin / 'model.pt'}")
    return 0


def _print_scores(test_metrics: dict) -> None:
    """One line per horizon: the model against the reference forecasts."""
    print(f"{'lead':5} {'':12} {'PR-AUC':>7} {'Brier skill':>12}")
    for h, m in test_metrics.items():
        if "pr_auc" not in m:
            print(f"{h:5} no observed flood in the test period, so no score")
            continue
        rows = {"model": m, **m.get("baselines", {})}
        for name, r in rows.items():
            lead = h if name == "model" else ""
            bss = r["brier_skill_vs_base_rate"]
            print(f"{lead:5} {name:12} {r['pr_auc']:7.3f} {bss:12.2f}")
        print(f"{'':5} {'base rate':12} {m['base_rate']:7.3f}")


def cmd_calibrate(args) -> int:
    from afriflood.service.model import recalibrate

    store = _store(args)
    d = store.settings.model_dir / args.basin
    if not (d / "model.pt").exists():
        sys.exit(
            f"{args.basin}: no model yet; run: afriflood train --basin {args.basin}"
        )
    card = recalibrate(store.get(args.basin), d, log=lambda m: print(m, flush=True))
    _print_scores(card["test_metrics"])
    return 0


def _print_assessment(a: dict) -> None:
    b = a["future_blindness"]
    verdict = "PASS" if b["passed"] else "FAIL"
    print(f"future blindness: {verdict} on {b['issue_days_checked']} issue days")
    for h, r in a["horizons"].items():
        if "scores" not in r:
            print(f"{h}: no observed flood, no score")
            continue
        s, c = r["scores"], r["calibration"]
        print(
            f"{h}: ECE {c['ece']:.3f}, observed rate inside the range in "
            f"{c['bins_inside_ensemble_range']} bins"
        )
        for n in ("model", "climatology", "persistence"):
            lo, hi = s[n]["pr_auc_ci"]
            print(f"    {n:12} PR-AUC {s[n]['pr_auc']:.3f} [{lo:.3f}, {hi:.3f}]")
        for n in ("climatology", "persistence"):
            dd = s[f"model_minus_{n}"]
            pr, bs = dd["pr_auc_ci"], dd["bss_ci"]
            print(
                f"    model - {n:12} PR-AUC [{pr[0]:+.3f}, {pr[1]:+.3f}]  "
                f"BSS [{bs[0]:+.3f}, {bs[1]:+.3f}]"
            )


def cmd_freeze(args) -> int:
    from afriflood.service.blind import freeze

    out = Path(args.out)
    if out.exists():
        sys.exit(f"{out} exists: a freeze is never overwritten")
    m = freeze(_store(args), args.basins, args.year)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(m, indent=2))
    print(f"froze {', '.join(args.basins)} for a blind test on {args.year}: {out}")
    print("commit and push it now, before extracting any data of that year")
    return 0


def cmd_blindtest(args) -> int:
    from afriflood.service.blind import blind_test

    manifest = json.loads(Path(args.manifest).read_text())
    store = _store(args)
    out = Path(args.out or f"runs/blind_{manifest['year']}")
    basins = args.basins or list(manifest["basins"])
    for b in basins:
        try:
            r = blind_test(
                store,
                manifest,
                b,
                Path(args.raw),
                Path(args.new_raw),
                out,
                n_boot=args.boot,
                log=lambda m: print(m, flush=True),
            )
        except (FileExistsError, ValueError, FileNotFoundError) as error:
            sys.exit(str(error))
        print(
            f"== {b}, {r['period'][0]}..{r['period'][1]}, {r['issue_days']} issue days"
        )
        _print_assessment(r)
    print(f"results: {out}")
    return 0


def cmd_audit(args) -> int:
    from afriflood.service.audit import audit_basin

    store = _store(args)
    d = store.settings.model_dir / args.basin
    if not (d / "model.pt").exists():
        sys.exit(
            f"{args.basin}: no model yet; run: afriflood train --basin {args.basin}"
        )
    a = audit_basin(
        store.get(args.basin), d, n_boot=args.boot, log=lambda m: print(m, flush=True)
    )
    _print_assessment(a)
    print(f"written: {d / 'audit.json'} ({a['seconds']:.0f}s)")
    return 0


def cmd_ablation(args) -> int:
    from afriflood.service.ablation import ablation_basin

    store = _store(args)
    d = store.settings.model_dir / args.basin
    if not (d / "model.pt").exists():
        sys.exit(
            f"{args.basin}: no model yet; run: afriflood train --basin {args.basin}"
        )
    a = ablation_basin(
        store.get(args.basin), d, n_boot=args.boot, log=lambda m: print(m, flush=True)
    )
    print(f"written: {d / 'ablation.json'} ({a['seconds']:.0f}s)")
    return 0


def cmd_train_gbdt(args) -> int:
    from afriflood.service.ablation import train_gbdt

    store = _store(args)
    d = store.settings.model_dir / args.basin
    if not (d / "card.json").exists():
        sys.exit(f"{args.basin}: train the network first (it fixes the split)")
    if (d / "gbdt.joblib").exists():
        sys.exit(f"{d / 'gbdt.joblib'} exists: a model to be frozen is never refitted")
    train_gbdt(store.get(args.basin), d, log=lambda m: print(m, flush=True))
    return 0


def cmd_evaluate(args) -> int:
    from afriflood.service.model import rescore

    store = _store(args)
    d = store.settings.model_dir / args.basin
    if not (d / "model.pt").exists():
        sys.exit(
            f"{args.basin}: no model yet; run: afriflood train --basin {args.basin}"
        )
    card = rescore(store.get(args.basin), d, log=lambda m: print(m, flush=True))
    print(f"test {card['test_period'][0]}..{card['test_period'][1]}")
    _print_scores(card["test_metrics"])
    return 0


def cmd_forecast(args) -> int:
    from afriflood.service.model import ForecastModel
    from afriflood.service.store import HORIZONS

    store = _store(args)
    basin = store.get(args.basin)
    path = store.settings.model_dir / args.basin / "model.pt"
    if not path.exists():
        sys.exit(
            f"no model for {args.basin}: run `afriflood train --basin {args.basin}`"
        )
    lo, hi = basin.issue_range
    when = date.fromisoformat(args.date) if args.date else hi
    if not lo <= when <= hi:
        sys.exit(f"--date must be within {lo}..{hi}")
    day = basin.day_index(when)
    p = ForecastModel.load(path).predict(basin, day)
    for k, h in enumerate(HORIZONS):
        m = p["mean"][k]
        print(
            f"{h}-day window from {when}: max {m.max():.1%}, mean {m.mean():.2%}, "
            f"cells >= {args.threshold:.0%}: {(m >= args.threshold).sum()}"
        )
    if args.out:
        art = _artifact(basin, day, p, args.threshold, path)
        Path(args.out).write_text(json.dumps(art, indent=2))
        print(f"wrote {args.out} (schema afriflood.api.schemas.ForecastArtifact)")
    return 0


def _artifact(basin, day, p, threshold, model_path) -> dict:
    """Cells above ``threshold`` in the public ForecastArtifact contract."""
    from datetime import UTC, datetime

    import numpy as np

    from afriflood.api.schemas import ForecastArtifact
    from afriflood.service.store import HORIZONS

    g = basin.meta["grid"]
    forecasts = []
    for k, h in enumerate(HORIZONS):
        rows, cols = np.nonzero(p["mean"][k] >= threshold)
        cells = []
        for r, c in zip(rows, cols, strict=True):
            mean = float(p["mean"][k][r, c])
            lower = min(float(p["lower"][k][r, c]), mean)
            upper = max(float(p["upper"][k][r, c]), mean)
            cells.append(
                {
                    "cell_id": f"{basin.id}-r{r}c{c}",
                    "latitude": round(g["north"] - (r + 0.5) * g["res"], 5),
                    "longitude": round(g["west"] + (c + 0.5) * g["res"], 5),
                    "probability": mean,
                    "lower_bound": lower,
                    "upper_bound": upper,
                    "uncertainty_status": "experimental",
                }
            )
        forecasts.append(
            {
                "horizon_days": h,
                "valid_date": basin.date_of(day + h).isoformat(),
                "cells": cells,
            }
        )
    art = {
        "issued_at": datetime.combine(
            basin.date_of(day), datetime.min.time(), UTC
        ).isoformat(),
        "model_version": f"afrifloodnet-{__version__}-{int(model_path.stat().st_mtime)}",
        "region": basin.id,
        "source_manifest_version": basin.meta.get("start_date", "unknown"),
        "forecasts": forecasts,
    }
    ForecastArtifact.model_validate(art)  # never write an artifact the API would refuse
    return art


def cmd_serve(args) -> int:
    import uvicorn

    s = _settings(args)
    os.environ["AFRIFLOOD_DATA_DIR"] = str(s.data_dir)
    os.environ["AFRIFLOOD_CACHE_DIR"] = str(s.cache_dir)
    os.environ["AFRIFLOOD_MODEL_DIR"] = str(s.model_dir)
    url = f"http://{args.host}:{args.port}"
    print(f"AfriFlood Explorer on {url}  (API docs: {url}/docs)", flush=True)
    uvicorn.run(
        "afriflood.api.app:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
        log_level="warning",
    )
    return 0


def cmd_demo(args) -> int:
    """Synthetic basin end to end: data, model, web app. No account or download."""
    s = _settings(args)
    make_demo_basin(s.data_dir)
    store = _store(args)
    store.prepare(DEMO_ID, force=True)
    if not (s.model_dir / DEMO_ID / "model.pt").exists() or args.retrain:
        from afriflood.service.model import train_basin

        print(
            "training a small model on the synthetic basin (about a minute)…",
            flush=True,
        )
        train_basin(
            store.get(DEMO_ID),
            s.model_dir / DEMO_ID,
            epochs=3,
            stride=3,
            log=lambda m: print(m, flush=True),
        )
    if args.no_serve:
        return 0
    return cmd_serve(args)


def make_demo_basin(
    data_dir: Path, n_days: int = 730, size: int = 64, seed: int = 7
) -> None:
    """A synthetic basin in the cube layout of real ones (S1 = full truth, S2 = cloud-masked).

    It is placed at 0°N 0°E in the Gulf of Guinea, open sea, so it can never be
    mistaken for a real place.
    """
    import numpy as np

    from afriflood.datasets.synthetic import ARCHETYPES, make_synthetic_cube

    data_dir.mkdir(parents=True, exist_ok=True)
    sudanian = next(a for a in ARCHETYPES if a.name == "sudanian")
    c = make_synthetic_cube(
        n_days=n_days, size=size, seed=seed, archetypes=(sudanian,), held_out=()
    )
    common = dict(
        rain_obs=c.rain_obs.astype(np.float32),
        rain_fcst=np.zeros((1, n_days, 3, 1, 1), np.float32),
        static=c.static.astype(np.float32),
        receiver=c.receiver.astype(np.int32),
        region_names=np.array([DEMO_ID]),
        start_doy=np.int64(1),
        has_oracle=np.bool_(True),
    )
    flood = c.flood.astype(np.uint8)
    obs = c.obs_mask.astype(bool)
    np.savez_compressed(
        data_dir / f"{DEMO_ID}-real-s1.npz",
        flood=flood,
        obs_mask=np.ones_like(obs),
        **common,
    )
    np.savez_compressed(
        data_dir / f"{DEMO_ID}-real-s2.npz", flood=flood & obs, obs_mask=obs, **common
    )
    res = 0.01
    meta = {
        "source": "synthetic",
        "name": "Synthetic demo basin (not a real place)",
        "start_date": "2020-01-01",
        "manifest": {
            "grid": {
                "west": 0.0,
                "south": 0.0,
                "east": size * res,
                "north": size * res,
                "res": res,
            }
        },
        "unreliable_months": [],
    }
    for s in ("s1", "s2"):
        (data_dir / f"{DEMO_ID}-real-{s}.json").write_text(json.dumps(meta, indent=2))


# ----------------------------------------------------------------------------- parser
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="afriflood",
        description="AfriFlood: observation-aware flood forecasting tool.",
    )
    ap.add_argument("--version", action="version", version=f"afriflood {__version__}")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--data", help="cube directory (default data/processed, env AFRIFLOOD_DATA_DIR)"
    )
    common.add_argument("--cache", help="serving cache (default data/serving/cache)")
    common.add_argument("--models", help="model directory (default models)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser(
        "doctor", parents=[common], help="check the installation and what is ready"
    ).set_defaults(fn=cmd_doctor)
    sub.add_parser(
        "basins", parents=[common], help="list basins and their status"
    ).set_defaults(fn=cmd_basins)

    p = sub.add_parser(
        "prepare", parents=[common], help="unpack basins into the fast serving cache"
    )
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--basin")
    g.add_argument("--all", action="store_true")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_prepare)

    p = sub.add_parser("extract", help="download a basin from Google Earth Engine")
    p.add_argument("--basin", required=True)
    p.add_argument(
        "--project", required=True, help="Earth Engine-enabled Cloud project"
    )
    p.add_argument("--start-year", type=int, default=2015)
    p.add_argument("--end-year", type=int, default=2025)
    p.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
        help="any area (degrees); then --basin is the new basin's name",
    )
    p.add_argument("--res", type=float, default=0.01, help="grid step, degrees")
    p.set_defaults(fn=cmd_extract)

    p = sub.add_parser(
        "import",
        parents=[common],
        help="your own data (.npz or NetCDF) -> a basin usable everywhere",
    )
    p.add_argument("--basin", help="id for the new basin (letters, digits, _)")
    p.add_argument("--file", help="input file; see `afriflood import --example`")
    p.add_argument("--name", help="display name")
    p.add_argument(
        "--raw", default="data/raw/user", help="where the raw layout is written"
    )
    p.add_argument(
        "--example", metavar="PATH", help="write a small valid input file and exit"
    )
    p.set_defaults(fn=cmd_import)

    p = sub.add_parser("build", help="assemble S1/S2 FloodCubes from an extraction")
    p.add_argument("--basin", required=True)
    p.set_defaults(fn=cmd_build)

    p = sub.add_parser(
        "train", parents=[common], help="train the web-app model for a basin"
    )
    p.add_argument("--basin", required=True)
    p.add_argument("--sensor", default="s1", choices=["s1", "s2"])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument(
        "--stride", type=int, default=4, help="use every n-th training day (speed)"
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="train even where radar labels are unreliable",
    )
    p.add_argument(
        "--no-history",
        action="store_true",
        help="ablation: no last-image / climatology inputs (earlier model)",
    )
    p.set_defaults(fn=cmd_train)

    p = sub.add_parser(
        "evaluate",
        parents=[common],
        help="score a trained model against climatology and persistence",
    )
    p.add_argument("--basin", required=True)
    p.set_defaults(fn=cmd_evaluate)

    p = sub.add_parser(
        "freeze",
        parents=[common],
        help="fix models and scoring rules before a blind test on a new year",
    )
    p.add_argument("--basins", nargs="+", required=True)
    p.add_argument("--year", type=int, required=True)
    p.add_argument("--out", required=True, help="manifest JSON to commit")
    p.set_defaults(fn=cmd_freeze)

    p = sub.add_parser(
        "blindtest",
        parents=[common],
        help="score frozen models once on the new year of a freeze manifest",
    )
    p.add_argument("--manifest", required=True)
    p.add_argument("--new-raw", required=True, help="extraction of the new year")
    p.add_argument("--raw", default="data/raw/ee", help="frozen extraction")
    p.add_argument("--basins", nargs="+")
    p.add_argument("--out", help="default runs/blind_<year>")
    p.add_argument("--boot", type=int, default=1000)
    p.set_defaults(fn=cmd_blindtest)

    p = sub.add_parser(
        "calibrate",
        parents=[common],
        help="recalibrate on the validation period (experimental: one year)",
    )
    p.add_argument("--basin", required=True)
    p.set_defaults(fn=cmd_calibrate)

    p = sub.add_parser(
        "audit",
        parents=[common],
        help="leakage check, calibration and score confidence intervals",
    )
    p.add_argument("--basin", required=True)
    p.add_argument("--boot", type=int, default=200, help="bootstrap resamples")
    p.set_defaults(fn=cmd_audit)

    p = sub.add_parser(
        "ablation",
        parents=[common],
        help="logistic / gradient boosting on the same inputs (development period)",
    )
    p.add_argument("--basin", required=True)
    p.add_argument("--boot", type=int, default=200, help="bootstrap resamples")
    p.set_defaults(fn=cmd_ablation)

    p = sub.add_parser(
        "train-gbdt",
        parents=[common],
        help="fit gradient boosting with history inputs, to freeze beside the net",
    )
    p.add_argument("--basin", required=True)
    p.set_defaults(fn=cmd_train_gbdt)

    p = sub.add_parser("forecast", parents=[common], help="hindcast one issue date")
    p.add_argument("--basin", required=True)
    p.add_argument("--date", help="issue date YYYY-MM-DD (default: latest)")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument(
        "--out", help="write a ForecastArtifact JSON (served by /v1/forecast)"
    )
    p.set_defaults(fn=cmd_forecast)

    for name, fn, hlp in (
        ("serve", cmd_serve, "run the web app and API"),
        ("demo", cmd_demo, "synthetic basin + model + web app, no account needed"),
    ):
        p = sub.add_parser(name, parents=[common], help=hlp)
        p.add_argument("--host", default="127.0.0.1")
        p.add_argument("--port", type=int, default=8000)
        p.add_argument("--reload", action="store_true")
        if name == "demo":
            p.add_argument("--retrain", action="store_true")
            p.add_argument(
                "--no-serve", action="store_true", help="prepare data and model only"
            )
        p.set_defaults(fn=fn)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
