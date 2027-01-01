"""Real-data FloodCubes assembled from the Earth Engine extraction.

``scripts/extract_ee.py`` writes, per region, ``static.npz`` and one ``<year>.npz``
per year (CHIRPS daily rain, Sentinel-1 / Sentinel-2 water and observed fractions
per acquisition date). This module turns them into a :class:`FloodCube` on a
continuous daily timeline, and compares the two label sources.

Conventions
-----------
- ``rain_obs``  CHIRPS daily (mm/day); NaN only on days CHIRPS has no image.
- ``rain_fcst`` no issue-time forecast archive is wired in yet (GFS is phase 2).
  ``forecast="none"`` stores zeros with shape ``(1, T, 3, 1, 1)`` (broadcast over
  the grid by :func:`build_inputs`); ``"perfect"`` stores future CHIRPS
  accumulations (a perfect-prognosis *upper bound*, never a skill claim).
- ``flood``     per-day flood label from one sensor: water fraction of the
  observed part of the cell, minus JRC permanent water, above ``min_excess``.
  It is the *observed* label, not latent truth, so ``has_oracle=False``.
- ``obs_mask``  the sensor observed at least ``min_obs_frac`` of the cell.
- ``receiver``  drainage graph from HydroSHEDS (conditioned DEM + flow
  accumulation), see :func:`drainage_graph`.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from afriflood.datasets.cube import HORIZONS, FloodCube

SENSORS = ("s1", "s2")
_D8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


# ----------------------------------------------------------------------------- raw io
def load_raw(raw_dir: str | Path) -> dict:
    """Read ``static.npz`` and every ``<year>.npz`` into one dict on a daily axis."""
    raw_dir = Path(raw_dir)
    static = dict(np.load(raw_dir / "static.npz"))
    years = sorted(int(p.stem) for p in raw_dir.glob("[0-9][0-9][0-9][0-9].npz"))
    if not years:
        raise FileNotFoundError(f"no <year>.npz in {raw_dir}")
    t0 = date(years[0], 1, 1)
    n_days = (date(years[-1] + 1, 1, 1) - t0).days
    H, W = static["elevation"].shape
    rain = np.full((n_days, H, W), np.nan, np.float32)
    sensors = {s: {"water": [], "obs": [], "day": []} for s in SENSORS}
    for y in years:
        z = np.load(raw_dir / f"{y}.npz")
        idx = [(date.fromisoformat(d) - t0).days for d in z["rain_days"]]
        r = z["rain"]
        # CHIRPS is land-only: Earth Engine returns -inf for its masked sea
        # pixels (coastal boxes). No rain falls on land there, so count it as 0.
        rain[idx] = np.where(np.isneginf(r), 0.0, r)
        for s in SENSORS:
            sensors[s]["water"].append(z[f"{s}_water"])
            sensors[s]["obs"].append(z[f"{s}_obs"])
            sensors[s]["day"] += [
                (date.fromisoformat(d) - t0).days for d in z[f"{s}_days"]
            ]
    for s in SENSORS:
        d = sensors[s]
        d["water"] = np.concatenate(d["water"])
        d["obs"] = np.concatenate(d["obs"])
        d["day"] = np.asarray(d["day"], np.int64)
        if len(np.unique(d["day"])) != len(d["day"]):
            raise ValueError(f"{s}: duplicate acquisition days")
    manifest = raw_dir / "manifest.json"
    return {
        "static": static,
        "rain": rain,
        "sensors": sensors,
        "start": t0,
        "n_days": n_days,
        "years": years,
        "manifest": json.loads(manifest.read_text()) if manifest.exists() else {},
    }


# ----------------------------------------------------------------------------- drainage
def drainage_graph(cond_dem: np.ndarray, flow_acc: np.ndarray) -> np.ndarray:
    """D8-style receiver of each cell on the coarse grid (flat index, -1 = none).

    Among neighbours not higher on the conditioned DEM, water goes to the one with
    the largest HydroSHEDS flow accumulation if that exceeds the cell's own (this
    follows the fine-scale river network through coarse-cell flats); otherwise to
    the steepest strict descent. No cycles are possible: along a cycle the DEM
    would be constant, so every edge would strictly increase flow accumulation.
    Cells with no receiver (domain outlets, pits) get -1.
    """
    H, W = cond_dem.shape
    z = cond_dem.astype(np.float64)
    a = flow_acc.astype(np.float64)
    receiver = np.full(H * W, -1, np.int64)
    for i in range(H):
        for j in range(W):
            best_acc, best_drop = None, None
            for di, dj in _D8:
                ii, jj = i + di, j + dj
                if not (0 <= ii < H and 0 <= jj < W) or z[ii, jj] > z[i, j]:
                    continue
                if a[ii, jj] > a[i, j] and (
                    best_acc is None or a[ii, jj] > a.flat[best_acc]
                ):
                    best_acc = ii * W + jj
                drop = (z[i, j] - z[ii, jj]) / np.hypot(di, dj)
                if drop > 0 and (best_drop is None or drop > best_drop[1]):
                    best_drop = (ii * W + jj, drop)
            if best_acc is not None:
                receiver[i * W + j] = best_acc
            elif best_drop is not None:
                receiver[i * W + j] = best_drop[0]
    return receiver.astype(np.int32)


def upstream_cells(receiver: np.ndarray) -> np.ndarray:
    """Number of grid cells draining through each cell (itself included)."""
    n = receiver.size
    indeg = np.bincount(receiver[receiver >= 0], minlength=n)
    area = np.ones(n)
    stack = list(np.flatnonzero(indeg == 0))
    while stack:  # topological order: donors before receivers
        c = stack.pop()
        r = receiver[c]
        if r >= 0:
            area[r] += area[c]
            indeg[r] -= 1
            if indeg[r] == 0:
                stack.append(r)
    if indeg.any():
        raise ValueError("drainage graph has a cycle")
    return area


def height_above_drainage(
    dem: np.ndarray, receiver: np.ndarray, min_upstream: int = 25
) -> np.ndarray:
    """HAND: height of each cell above the first downstream channel cell.

    Channel cells are those with at least ``min_upstream`` grid cells upstream.
    Cells whose path never meets a channel are measured against their outlet.
    """
    z = dem.astype(np.float64).ravel()
    river = upstream_cells(receiver) >= min_upstream
    hand = np.full(z.size, np.nan)
    hand[river] = 0.0
    for c in range(z.size):
        path, k = [], c
        while k >= 0 and np.isnan(hand[k]):
            path.append(k)
            last, k = k, receiver[k]
        base = z[last] if k < 0 else z[k] - hand[k]
        for p in path:
            hand[p] = z[p] - base
    return np.maximum(hand, 0.0).reshape(dem.shape).astype(np.float32)


def region_hand(raw: dict) -> np.ndarray:
    s = raw["static"]
    return height_above_drainage(
        s["cond_dem_min"], drainage_graph(s["cond_dem_min"], s["flow_acc_max"])
    )


# ----------------------------------------------------------------------------- labels
def sensor_labels(
    raw: dict,
    sensor: str,
    min_obs_frac: float = 0.5,
    min_excess: float = 0.1,
    hand: np.ndarray | None = None,
    hand_max: float | None = 15.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-acquisition flood label and observation mask, ``(dates, H, W)``.

    flood = observed and (water / observed fraction - permanent water) >= min_excess,
    and, if ``hand_max`` is set, the cell lies at most ``hand_max`` m above drainage
    (higher cells are observed but cannot be flooded by the river).
    """
    d = raw["sensors"][sensor]
    perm = raw["static"]["permanent_water"].astype(np.float32)
    o = d["obs"].astype(np.float32)
    w = d["water"].astype(np.float32)
    seen = o >= min_obs_frac
    with np.errstate(invalid="ignore", divide="ignore"):
        frac = np.where(seen, w / np.maximum(o, 1e-6), 0.0)
    flood = seen & (np.clip(frac, 0, 1) - perm >= min_excess)
    if hand_max is not None:
        hand = region_hand(raw) if hand is None else hand
        flood &= (hand <= hand_max)[None]
    return flood, seen


def false_alarm_by_month(
    raw: dict,
    sensor: str,
    hand: np.ndarray | None = None,
    hand_min: float = 50.0,
    **kw,
) -> np.ndarray:
    """Water detections on cells > ``hand_min`` m above drainage, per calendar month.

    Such cells cannot be river-flooded, so this rate estimates the sensor's false
    alarm rate using that sensor alone (no cross-sensor tuning). Returns (12,).
    """
    hand = region_hand(raw) if hand is None else hand
    f, o = sensor_labels(raw, sensor, hand_max=None, **kw)
    high = hand > hand_min
    months = month_of(raw, raw["sensors"][sensor]["day"])
    rate = np.full(12, np.nan)
    for m in range(1, 13):
        k = months == m
        n = o[k][:, high].sum()
        if n:
            rate[m - 1] = f[k][:, high].sum() / n
    return rate


def month_of(raw: dict, days: np.ndarray) -> np.ndarray:
    t0 = raw["start"]
    return np.array([(t0 + timedelta(days=int(d))).month for d in days], np.int64)


def daily_labels(
    raw: dict, sensor: str, unreliable_months: tuple[int, ...] = (), **kw
) -> tuple[np.ndarray, np.ndarray]:
    """Sensor labels on the full daily axis: ``flood`` uint8 and ``obs`` bool, (T,H,W).

    Acquisitions in ``unreliable_months`` are marked unobserved (not dry).
    """
    f, o = sensor_labels(raw, sensor, **kw)
    if unreliable_months:
        bad = np.isin(month_of(raw, raw["sensors"][sensor]["day"]), unreliable_months)
        f[bad] = False
        o[bad] = False
    T = raw["n_days"]
    H, W = f.shape[1:]
    flood = np.zeros((T, H, W), np.uint8)
    obs = np.zeros((T, H, W), bool)
    days = raw["sensors"][sensor]["day"]
    flood[days] = f
    obs[days] = o
    return flood, obs


# ----------------------------------------------------------------------------- cube
def _zscore(x: np.ndarray) -> np.ndarray:
    return ((x - x.mean()) / (x.std() + 1e-8)).astype(np.float32)


def static_channels(static: dict) -> np.ndarray:
    """The 3 static channels in the v2 layout: elevation, log upstream area, built-up."""
    return np.stack(
        [
            _zscore(static["elevation"]),
            _zscore(np.log(np.maximum(static["flow_acc_max"], 1.0))),
            ((static["built_up"] - 0.15) / 0.15).astype(np.float32),
        ]
    )


def _perfect_forecast(rain: np.ndarray) -> np.ndarray:
    T, H, W = rain.shape
    r = np.nan_to_num(rain, nan=0.0).astype(np.float64)
    csum = np.concatenate([np.zeros((1, H, W)), np.cumsum(r, 0)], 0)
    out = np.zeros((1, T, len(HORIZONS), H, W), np.float16)
    t = np.arange(T)
    for i, h in enumerate(HORIZONS):
        end = np.minimum(t + 1 + h, T)
        out[0, :, i] = (csum[end] - csum[np.minimum(t + 1, T)]).astype(np.float16)
    return out


def build_real_cube(
    raw_dir: str | Path | dict,
    sensor: str = "s1",
    forecast: str = "none",
    min_obs_frac: float = 0.5,
    min_excess: float = 0.1,
    hand_max: float | None = 15.0,
    max_false_alarm: float | None = 0.01,
    region_name: str | None = None,
    unreliable_months: tuple[int, ...] | None = None,
) -> FloodCube:
    """Assemble a one-region real :class:`FloodCube` from an EE extraction.

    Calendar months whose sensor-only false-alarm estimate
    (:func:`false_alarm_by_month`) exceeds ``max_false_alarm`` are treated as
    unobserved for that sensor. ``unreliable_months`` (1-12) pins that list
    instead, e.g. to process new data exactly like a frozen model's data.
    """
    if sensor not in SENSORS:
        raise ValueError(f"sensor must be one of {SENSORS}")
    raw = raw_dir if isinstance(raw_dir, dict) else load_raw(raw_dir)
    s = raw["static"]
    T = raw["n_days"]
    H, W = s["elevation"].shape
    receiver = drainage_graph(s["cond_dem_min"], s["flow_acc_max"])
    hand = height_above_drainage(s["cond_dem_min"], receiver)
    kw = dict(min_obs_frac=min_obs_frac, min_excess=min_excess)
    fa = false_alarm_by_month(raw, sensor, hand=hand, **kw)
    if unreliable_months is not None:
        bad = tuple(int(m) for m in unreliable_months)
    elif max_false_alarm is None:
        bad = ()
    else:
        bad = tuple(int(m) + 1 for m in np.flatnonzero(fa > max_false_alarm))
    flood, obs = daily_labels(
        raw, sensor, unreliable_months=bad, hand=hand, hand_max=hand_max, **kw
    )
    if forecast == "none":
        fcst = np.zeros((1, T, len(HORIZONS), 1, 1), np.float32)
    elif forecast == "perfect":
        fcst = _perfect_forecast(raw["rain"])
    else:
        raise ValueError("forecast must be 'none' or 'perfect'")
    name = region_name or raw["manifest"].get("region", "region")
    start = raw["start"]
    return FloodCube(
        rain_obs=raw["rain"][None],
        rain_fcst=fcst,
        static=static_channels(s)[None],
        flood=flood[None],
        obs_mask=obs[None],
        region_names=[name],
        start_doy=start.timetuple().tm_yday,
        has_oracle=False,
        receiver=receiver[None],
        meta={
            "source": "earthengine",
            "sensor": sensor,
            "forecast": forecast,
            "start_date": start.isoformat(),
            "end_date": (start + timedelta(days=T - 1)).isoformat(),
            "min_obs_frac": min_obs_frac,
            "min_excess": min_excess,
            "hand_max": hand_max,
            "max_false_alarm": max_false_alarm,
            "false_alarm_by_month": [None if np.isnan(x) else float(x) for x in fa],
            "unreliable_months": list(bad),
            "manifest": raw["manifest"],
        },
    )
