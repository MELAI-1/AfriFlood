"""A one-shot blind test of frozen models on a year they have never seen.

Two steps, in this order:

1. ``afriflood freeze`` writes a manifest (model SHA-256 fingerprints, training
   period, label settings, code commit, scoring rules) **before** the new
   year's data exist locally. Commit and push it: the timestamp proves the
   models and the rules were fixed first.
2. ``afriflood blindtest`` loads the new year's extraction, checks every model
   still matches its fingerprint, processes the new data with the frozen label
   settings, checks the rebuilt history matches the data the model was trained
   on, and scores every eligible issue day of the new year once. It refuses to
   run again on a basin whose result exists.

Scoring is :func:`afriflood.service.audit.assess`: look-ahead check,
calibration, and model vs climatology vs persistence with paired 30-day block
bootstrap intervals. The reference forecasts are fitted on the frozen training
period, like the model.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import numpy as np

from afriflood import __version__
from afriflood.datasets.cube import MAX_LEAD, PAST_DAYS, FloodCube
from afriflood.datasets.real import build_real_cube, load_raw
from afriflood.service.audit import assess
from afriflood.service.baselines import Baselines
from afriflood.service.model import ForecastModel
from afriflood.service.store import BasinStore

RULES = {
    "issue_days": (
        "every day d of the target year such that CHIRPS rain exists for each of "
        f"the {PAST_DAYS} days d-{PAST_DAYS - 1}..d and d+{MAX_LEAD} is not after "
        "the last Sentinel-1 acquisition of the extraction"
    ),
    "labels": "Sentinel-1, observed cells only (unobserved is not dry), frozen label settings",
    "references": "climatology and persistence fitted on the frozen training period",
    "intervals": "95 % paired block bootstrap over 30-day blocks, 1000 resamples",
    "primary": (
        "3-day PR-AUC: the model beats a reference in a basin if the 95 % "
        "interval of (model - reference) lies above 0"
    ),
    "secondary": "same at 1 and 7 days, and for Brier skill",
    "reporting": "all basins, horizons and metrics are reported, whatever the outcome",
}
N_BOOT = 1000


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _git_commit(root: Path) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def freeze(store: BasinStore, basins: list[str], year: int) -> dict:
    """The manifest fixing models, data settings and scoring rules for ``year``."""
    entries = {}
    for b in basins:
        mdir = store.settings.model_dir / b
        card = json.loads((mdir / "card.json").read_text())
        side = json.loads(
            (store.settings.data_dir / f"{b}-real-{card['sensor']}.json").read_text()
        )
        end = date.fromisoformat(side["end_date"])
        if end.year >= year:
            raise ValueError(f"{b}: its data already reach {end}, inside {year}")
        entries[b] = {
            "model_sha256": sha256(mdir / "model.pt"),
            **(
                {"gbdt_sha256": sha256(mdir / "gbdt.joblib")}
                if (mdir / "gbdt.joblib").exists()
                else {}
            ),
            "sensor": card["sensor"],
            "train_period": card["train_period"],
            "history_inputs": card.get("history_inputs", False),
            "calibration": card.get("calibration"),
            "data_end": side["end_date"],
            "labels": {
                k: side.get(k)
                for k in (
                    "min_obs_frac",
                    "min_excess",
                    "hand_max",
                    "unreliable_months",
                )
            },
        }
    return {
        "year": year,
        "frozen_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_commit": _git_commit(Path(__file__).resolve().parents[3]),
        "library_version": __version__,
        "rules": RULES,
        "basins": entries,
    }


class CubeBasin:
    """The minimal basin interface the model and the audit need, over a cube."""

    def __init__(self, basin_id: str, cube: FloodCube, start: date) -> None:
        self.id, self._cube, self.start = basin_id, cube, start

    def cube(self, sensor: str = "s1") -> FloodCube:
        return self._cube

    def date_of(self, i: int) -> date:
        return self.start + timedelta(days=int(i))


def combined_raw(old_dir: Path, new_dir: Path, year: int) -> dict:
    """Frozen static layers and years plus the new ``<year>.npz``."""
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        for f in old_dir.iterdir():
            if f.name in ("static.npz", "manifest.json") or (
                f.suffix == ".npz" and f.stem.isdigit() and int(f.stem) < year
            ):
                (t / f.name).symlink_to(f.resolve())
        (t / f"{year}.npz").symlink_to((new_dir / f"{year}.npz").resolve())
        return load_raw(t)


def eligible_days(raw: dict, cube: FloodCube, sensor: str, year: int) -> np.ndarray:
    t0 = raw["start"]
    first = (date(year, 1, 1) - t0).days
    has_rain = ~np.all(np.isnan(raw["rain"]), axis=(1, 2))
    last_obs = int(raw["sensors"][sensor]["day"].max())
    days = []
    for d in range(first, cube.n_days - MAX_LEAD):
        if d + MAX_LEAD <= last_obs and has_rain[d - PAST_DAYS + 1 : d + 1].all():
            days.append(d)
    return np.asarray(days)


def check_history(store: BasinStore, basin_id: str, sensor: str, cube) -> int:
    """The rebuilt cube must equal the frozen data on their common days."""
    b = store.get(basin_id)
    n = b.n_days
    checks = {
        "rain": (b._arr("rain"), cube.rain_obs[0, :n]),
        "flood": (b._arr(f"{sensor}_flood"), cube.flood[0, :n]),
        "obs": (b._arr(f"{sensor}_obs"), cube.obs_mask[0, :n]),
        "static": (b._arr("static"), cube.static[0]),
    }
    for name, (old, new) in checks.items():
        if not np.array_equal(
            np.asarray(old), np.asarray(new).astype(old.dtype), equal_nan=name == "rain"
        ):
            raise ValueError(
                f"{basin_id}: rebuilt {name} differs from the frozen data: "
                "the new extraction or settings do not match"
            )
    return n


def head_to_head(net, gbdt, basin, days: np.ndarray, n_boot: int = N_BOOT) -> dict:
    """Paired block bootstrap of the network minus gradient boosting, per horizon."""
    from afriflood.datasets.cube import HORIZONS, window_labels
    from afriflood.service.audit import BLOCK_DAYS, paired_bootstrap

    cube = basin.cube(net.sensor)
    k = len(HORIZONS)
    acc = {n: [[] for _ in range(k)] for n in ("model", "gbdt", "y", "block")}
    for d in days:
        d = int(d)
        fn, fg = net.predict(basin, d)["mean"], gbdt.predict(basin, d)["mean"]
        lab = window_labels(cube, 0, d)
        for i in range(k):
            m = lab["m_obs"][i] > 0
            acc["model"][i].append(fn[i][m])
            acc["gbdt"][i].append(fg[i][m])
            acc["y"][i].append(lab["y_obs"][i][m])
            acc["block"][i].append(np.full(int(m.sum()), d // BLOCK_DAYS))
    out = {}
    for i, h in enumerate(HORIZONS):
        cat = {n: np.concatenate(v[i]) for n, v in acc.items()}
        if cat["y"].sum() == 0:
            continue
        out[f"{h}d"] = paired_bootstrap(
            {"model": cat["model"], "gbdt": cat["gbdt"]},
            cat["y"],
            cat["block"],
            n_boot=n_boot,
        )
    return out


def blind_test(
    store: BasinStore,
    manifest: dict,
    basin_id: str,
    old_raw: Path,
    new_raw: Path,
    out_dir: Path,
    n_boot: int = N_BOOT,
    log=print,
) -> dict:
    out_path = out_dir / f"{basin_id}.json"
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists: the blind test runs once per basin")
    year = int(manifest["year"])
    entry = manifest["basins"][basin_id]
    mdir = store.settings.model_dir / basin_id
    if sha256(mdir / "model.pt") != entry["model_sha256"]:
        raise ValueError(f"{basin_id}: model.pt changed since the freeze")
    t0 = time.time()
    raw = combined_raw(old_raw / basin_id, new_raw / basin_id, year)
    lab = entry["labels"]
    cube = build_real_cube(
        raw,
        sensor=entry["sensor"],
        min_obs_frac=lab["min_obs_frac"],
        min_excess=lab["min_excess"],
        hand_max=lab["hand_max"],
        unreliable_months=tuple(lab["unreliable_months"] or ()),
        region_name=basin_id,
    )
    n_old = check_history(store, basin_id, entry["sensor"], cube)
    log(f"{basin_id}: history matches the frozen data ({n_old} days)")
    basin = CubeBasin(basin_id, cube, raw["start"])
    days = eligible_days(raw, cube, entry["sensor"], year)
    if len(days) == 0:
        raise ValueError(f"{basin_id}: no eligible issue day in {year}")
    a, b = (date.fromisoformat(x) for x in entry["train_period"])
    i0, i1 = (a - raw["start"]).days, (b - raw["start"]).days
    train = np.arange(i0, i1 + 1)
    ref = Baselines.fit(cube, train, [basin.date_of(d) for d in train])
    model = ForecastModel.load(mdir / "model.pt")
    log(f"{basin_id}: scoring {len(days)} issue days of {year}")
    res = {
        "basin": basin_id,
        "year": year,
        "model_sha256": entry["model_sha256"],
        "run_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "code_commit": _git_commit(Path(__file__).resolve().parents[3]),
        "frozen_at": manifest["frozen_at"],
    }
    res |= assess(model, basin, days, ref, n_blind=12, n_boot=n_boot, log=log)
    if "gbdt_sha256" in entry:
        from afriflood.service.ablation import TabularForecaster

        if sha256(mdir / "gbdt.joblib") != entry["gbdt_sha256"]:
            raise ValueError(f"{basin_id}: gbdt.joblib changed since the freeze")
        gbdt = TabularForecaster.load(mdir / "gbdt.joblib")
        log(f"{basin_id}: gradient boosting on the same days")
        res["gbdt"] = assess(gbdt, basin, days, ref, n_blind=12, n_boot=n_boot, log=log)
        res["net_vs_gbdt"] = head_to_head(model, gbdt, basin, days, n_boot)
    res["seconds"] = round(time.time() - t0, 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    return res
