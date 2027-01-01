"""Basin data store for the web app: discovery, memory-mapped serving cache, queries.

Real cubes (``<data>/<basin>-real-{s1,s2}.npz``) are compressed and ~0.7 GB each
once decompressed, too much to hold ten in memory. On first access a basin is
unpacked once into ``<cache>/<basin>/*.npy`` and memory-mapped from then on, so a
request only touches the pages it reads.
"""

from __future__ import annotations

import base64
import json
import os
import threading
import warnings
from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import cached_property
from pathlib import Path

import numpy as np

from afriflood.datasets.cube import HORIZONS, MAX_LEAD, PAST_DAYS, FloodCube

SENSORS = ("s1", "s2")
CACHE_VERSION = 1


def encode_u8(a: np.ndarray) -> str:
    """Base64 of a uint8 grid (row-major, row 0 = north)."""
    return base64.b64encode(np.ascontiguousarray(a, np.uint8).tobytes()).decode()


def encode_prob(p: np.ndarray) -> str:
    """Probabilities in [0, 1] as uint8 steps of 1/255 (NaN -> 0)."""
    return encode_u8(np.round(np.clip(np.nan_to_num(p), 0, 1) * 255))


@dataclass(frozen=True)
class Settings:
    """Where the app reads data and models; every path is overridable by env var."""

    data_dir: Path = Path("data/processed")
    cache_dir: Path = Path("data/serving/cache")
    model_dir: Path = Path("models")
    summary_path: Path = Path("runs/africa_label_bias.json")

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ.get
        d = cls()
        return cls(
            data_dir=Path(env("AFRIFLOOD_DATA_DIR", d.data_dir)),
            cache_dir=Path(env("AFRIFLOOD_CACHE_DIR", d.cache_dir)),
            model_dir=Path(env("AFRIFLOOD_MODEL_DIR", d.model_dir)),
            summary_path=Path(env("AFRIFLOOD_SUMMARY", d.summary_path)),
        )


class BasinNotFoundError(KeyError):
    pass


@dataclass
class Basin:
    """One basin's served arrays (memory-mapped) and metadata."""

    id: str
    root: Path
    meta: dict
    arrays: dict = field(default_factory=dict)

    def _arr(self, name: str) -> np.ndarray:
        if name not in self.arrays:
            path = self.root / f"{name}.npy"
            if not path.exists():
                raise KeyError(name)
            self.arrays[name] = np.load(path, mmap_mode="r")
        return self.arrays[name]

    @property
    def sensors(self) -> list[str]:
        return [s for s in SENSORS if (self.root / f"{s}_flood.npy").exists()]

    @property
    def start(self) -> date:
        return date.fromisoformat(self.meta["start_date"])

    @property
    def n_days(self) -> int:
        return int(self.meta["n_days"])

    @property
    def shape(self) -> tuple[int, int]:
        return tuple(self.meta["shape"])

    def day_index(self, d: date) -> int:
        return (d - self.start).days

    def date_of(self, i: int) -> date:
        return self.start + timedelta(days=int(i))

    @property
    def issue_range(self) -> tuple[date, date]:
        """Issue dates with a full input history and a full 7-day verification window."""
        return self.date_of(PAST_DAYS + 23), self.date_of(self.n_days - MAX_LEAD - 1)

    def cube(self, sensor: str = "s1") -> FloodCube:
        """A FloodCube view over the memory-mapped arrays (no copy)."""
        return FloodCube(
            rain_obs=self._arr("rain")[None],
            rain_fcst=np.zeros((1, self.n_days, len(HORIZONS), 1, 1), np.float32),
            static=self._arr("static")[None],
            flood=self._arr(f"{sensor}_flood")[None],
            obs_mask=self._arr(f"{sensor}_obs")[None],
            region_names=[self.id],
            start_doy=self.start.timetuple().tm_yday,
            has_oracle=bool(self.meta.get("synthetic", False)),
            receiver=self._arr("receiver")[None],
            meta=dict(self.meta),
        )

    def rivers(self) -> np.ndarray:
        return self._arr("rivers")

    def window(self, sensor: str, day: int, days: int = MAX_LEAD):
        """Any flood / any observation over issue day + 1 .. + ``days``."""
        sl = slice(day + 1, day + 1 + days)
        f = np.asarray(self._arr(f"{sensor}_flood")[sl]).max(0)
        o = np.asarray(self._arr(f"{sensor}_obs")[sl]).max(0)
        return f, o

    def acquisitions(self, sensor: str, day: int, days: int = MAX_LEAD) -> list[dict]:
        frac = self._arr(f"{sensor}_obsfrac")
        out = []
        for i in range(day + 1, min(day + 1 + days, self.n_days)):
            if frac[i] > 0:
                out.append(
                    {"date": self.date_of(i).isoformat(), "observed": float(frac[i])}
                )
        return out

    def suggested_date(self, months=None) -> date:
        """Issue date just before the largest radar-seen flood of the last 365 days
        (restricted to the flood-season ``months`` when given)."""
        lo, hi = self.issue_range
        a, b = max(self.day_index(lo), self.day_index(hi) - 365), self.day_index(hi)
        try:
            sl = slice(
                a + 1, b + 2
            )  # flooded area = flooded share of seen x seen share
            frac = np.asarray(self._arr("s1_floodfrac")[sl]) * np.asarray(
                self._arr("s1_obsfrac")[sl]
            )
        except KeyError:
            return hi
        if months:
            ok = [self.date_of(a + 1 + i).month in months for i in range(len(frac))]
            frac = np.where(ok, frac, 0)
        if not np.any(frac > 0):
            return hi
        return self.date_of(a + int(np.argmax(frac)) - 2 + 1)

    def rain_window(self, day: int, back: int = 3) -> np.ndarray:
        r = np.asarray(self._arr("rain")[max(0, day - back + 1) : day + 1])
        return np.nansum(r, 0)

    @cached_property
    def timeseries(self) -> dict:
        return json.loads((self.root / "timeseries.json").read_text())


class BasinStore:
    """Discovers basins on disk and serves them; thread-safe lazy preparation."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self._basins: dict[str, Basin] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ discovery
    def available(self) -> list[str]:
        """Basins with a prepared cache or an S1 cube to prepare from."""
        s = self.settings
        ids = {
            p.name.removesuffix("-real-s1.npz")
            for p in s.data_dir.glob("*-real-s1.npz")
        }
        if s.cache_dir.exists():
            ids |= {p.parent.name for p in s.cache_dir.glob("*/meta.json")}
        return sorted(ids)

    @cached_property
    def summary(self) -> dict[str, dict]:
        """Per-basin label-bias summary (``scripts/africa_summary.py``), if present."""
        p = self.settings.summary_path
        if not p.exists():
            return {}
        return {r["region"]: r for r in json.loads(p.read_text())}

    def get(self, basin_id: str) -> Basin:
        if basin_id in self._basins:
            return self._basins[basin_id]
        if basin_id not in self.available():
            raise BasinNotFoundError(basin_id)
        with self._lock:
            if basin_id not in self._basins:
                root = self.prepare(basin_id)
                meta = json.loads((root / "meta.json").read_text())
                self._basins[basin_id] = Basin(basin_id, root, meta)
        return self._basins[basin_id]

    # ------------------------------------------------------------------ cache
    def prepare(self, basin_id: str, force: bool = False) -> Path:
        """Unpack a basin's cubes into the memory-mappable serving cache (once)."""
        root = self.settings.cache_dir / basin_id
        meta_path = root / "meta.json"
        src = self.settings.data_dir
        stamp = _source_stamp(src, basin_id)
        if meta_path.exists() and not force:
            meta = json.loads(meta_path.read_text())
            # a rebuilt cube invalidates the cache (a stale one once fed a model
            # the pre-fix cube of a coastal basin)
            if meta.get("cache_version") == CACHE_VERSION and (
                not stamp or meta.get("source_stamp") == stamp
            ):
                return root
        if not (src / f"{basin_id}-real-s1.npz").exists():
            raise BasinNotFoundError(basin_id)
        root.mkdir(parents=True, exist_ok=True)
        side = src / f"{basin_id}-real-s1.json"
        cube_meta = json.loads(side.read_text()) if side.exists() else {}
        days = None
        for s in SENSORS:
            path = src / f"{basin_id}-real-{s}.npz"
            if not path.exists():
                continue
            with np.load(path) as z:
                if s == "s1":
                    rain = z["rain_obs"][0]
                    days = rain.shape[0]
                    _save(root / "rain.npy", rain)
                    with np.errstate(all="ignore"), warnings.catch_warnings():
                        warnings.simplefilter(
                            "ignore", RuntimeWarning
                        )  # days without CHIRPS
                        _save(
                            root / "rain_mean.npy",
                            np.nanmean(rain.reshape(days, -1), 1),
                        )
                    del rain
                    _save(root / "static.npy", z["static"][0])
                    receiver = z["receiver"][0]
                    _save(root / "receiver.npy", receiver)
                    _save(
                        root / "rivers.npy",
                        _river_mask(receiver, z["static"][0].shape[1:]),
                    )
                    shape = z["static"][0].shape[1:]
                    synthetic = (
                        bool(z["has_oracle"]) if "has_oracle" in z.files else False
                    )
                flood = z["flood"][0]
                obs = z["obs_mask"][0].astype(np.uint8)
                _save(root / f"{s}_flood.npy", flood)
                _save(root / f"{s}_obs.npy", obs)
                n = obs.reshape(len(obs), -1)
                _save(root / f"{s}_obsfrac.npy", n.mean(1).astype(np.float32))
                fl = (flood.reshape(len(flood), -1) & n).sum(1)
                _save(
                    root / f"{s}_floodfrac.npy",
                    (fl / np.maximum(n.sum(1), 1)).astype(np.float32),
                )
                del flood, obs, n
        grid = cube_meta.get("manifest", {}).get("grid") or _grid_from_regions(basin_id)
        start = cube_meta.get("start_date", "2015-01-01")
        meta = {
            "cache_version": CACHE_VERSION,
            "source_stamp": stamp,
            "id": basin_id,
            "name": cube_meta.get("name"),
            "source": cube_meta.get("source"),
            "start_date": start,
            "n_days": int(days),
            "shape": list(map(int, shape)),
            "grid": grid,
            "synthetic": synthetic or cube_meta.get("source") == "synthetic",
            "unreliable_months": cube_meta.get("unreliable_months", []),
        }
        _write_timeseries(root, meta)
        (root / "meta.json").write_text(json.dumps(meta, indent=2))
        return root

    # ------------------------------------------------------------------ descriptions
    def describe(self, basin_id: str, load: bool = False) -> dict:
        """Public description of a basin (cheap unless ``load``)."""
        s = self.summary.get(basin_id, {})
        out = {
            "id": basin_id,
            "name": s.get("name") or _pretty(basin_id),
            "regime": s.get("regime"),
            "tier": s.get("tier", "unknown"),
            "flood_season": s.get("flood_season", []),
            "label_bias": {
                k: s[k]
                for k in (
                    "s2_obs_dry",
                    "s2_obs_heavy",
                    "s1_obs_heavy",
                    "s2_unobs_of_s1_floods_heavy",
                    "naive_false_negative_season",
                    "s2_recall_of_s1_when_both_see",
                )
                if k in s
            },
            "grid": _grid_from_regions(basin_id),
        }
        root = self.settings.cache_dir / basin_id
        if load or (root / "meta.json").exists():
            b = self.get(basin_id)
            lo, hi = b.issue_range
            out.update(
                name=s.get("name") or b.meta.get("name") or out["name"],
                tier=(
                    "synthetic"
                    if b.meta.get("synthetic")
                    else "user" if b.meta.get("source") == "user" else out["tier"]
                ),
                grid=b.meta["grid"],
                shape=b.meta["shape"],
                sensors=b.sensors,
                synthetic=b.meta.get("synthetic", False),
                issue_dates={"min": lo.isoformat(), "max": hi.isoformat()},
                suggested_date=b.suggested_date(s.get("flood_season")).isoformat(),
                unreliable_months=b.meta.get("unreliable_months", []),
            )
        return out


# ----------------------------------------------------------------------------- helpers
def _save(path: Path, a: np.ndarray) -> None:
    tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npy")
    np.save(tmp, a)
    os.replace(tmp, path)


def _river_mask(receiver: np.ndarray, shape, min_upstream: int = 40) -> np.ndarray:
    from afriflood.datasets.real import upstream_cells

    try:
        return (
            (upstream_cells(receiver) >= min_upstream).reshape(shape).astype(np.uint8)
        )
    except ValueError:
        return np.zeros(shape, np.uint8)


def _grid_from_regions(basin_id: str) -> dict | None:
    from dataclasses import asdict

    from afriflood.datasets.earthengine import REGIONS

    g = REGIONS.get(basin_id)
    return asdict(g) if g else None


def _pretty(basin_id: str) -> str:
    return basin_id.replace("_", " ").title()


def _write_timeseries(root: Path, meta: dict) -> None:
    """Daily basin-mean rain, and per-sensor observed / flooded share of the basin."""
    start = date.fromisoformat(meta["start_date"])
    rain = np.load(root / "rain_mean.npy")
    out = {
        "start_date": meta["start_date"],
        "dates": [(start + timedelta(days=i)).isoformat() for i in range(len(rain))],
        "rain_mm": [None if np.isnan(v) else round(float(v), 2) for v in rain],
    }
    for s in SENSORS:
        p = root / f"{s}_obsfrac.npy"
        if not p.exists():
            continue
        o = np.load(p)
        f = np.load(root / f"{s}_floodfrac.npy")
        out[f"{s}_observed"] = [round(float(v), 4) if v > 0 else None for v in o]
        out[f"{s}_flooded"] = [
            round(float(fv), 5) if ov > 0 else None for fv, ov in zip(f, o, strict=True)
        ]
    (root / "timeseries.json").write_text(json.dumps(out))


def _source_stamp(src: Path, basin_id: str) -> dict:
    """Size and modification time of a basin's cubes, to detect a rebuild."""
    out = {}
    for s in SENSORS:
        p = src / f"{basin_id}-real-{s}.npz"
        if p.exists():
            st = p.stat()
            out[s] = [st.st_size, st.st_mtime_ns]
    return out
