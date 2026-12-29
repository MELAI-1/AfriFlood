"""Bring your own data: turn a user's grids into AfriFlood basins.

Two routes lead to the same result, a basin the web app, ``afriflood train`` and
the library can use:

1. **Any area, public satellites** (needs Earth Engine): ``afriflood extract
   --basin <id> --bbox W S E N --project <p>``, then ``afriflood build``.
2. **Your own files** (no account): one ``.npz`` or NetCDF (``.nc``, needs
   ``xarray``) with the variables below, then ``afriflood import``.

Input format (all grids on one regular lat/lon grid, daily time step)::

    lat            (H,)        cell-centre latitudes, either order
    lon            (W,)        cell-centre longitudes, increasing
    time           (T,)        dates of ``rain`` (ISO strings or datetime64)
    rain           (T, H, W)   rainfall, mm/day (NaN = missing)
    elevation      (H, W)      metres
    flow_acc       (H, W)      optional: upstream area (any unit); else D8 from elevation
    permanent_water (H, W)     optional: fraction 0-1 of permanent water (rivers, lakes)
    built_up       (H, W)      optional: fraction 0-1 of built-up land

    flood labels, one or two sources named s1 and s2 (s1 is the reference the
    model trains on; s2 is optional, e.g. an optical product to compare with):
    dates_s1       (N,)        dates with a flood map
    water_s1       (N, H, W)   flooded fraction (or 0/1) of each cell that date
    observed_s1    (N, H, W)   optional: observed fraction (or 0/1); default 1
                               (use 0 where clouds, gaps or no survey: never "dry")

Your labels can come from anything that maps water on dates: drone or field
surveys, a national flood-extent product, SAR you processed yourself. Cells that
were not observed must be marked unobserved, not dry. That distinction is the
point of AfriFlood.
"""

from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path

import numpy as np

SOURCES = ("s1", "s2")
MAX_CELLS = 400 * 400


class ImportFormatError(ValueError):
    pass


# ----------------------------------------------------------------------------- reading
def read_user_file(path: str | Path) -> dict[str, np.ndarray]:
    """Read an ``.npz`` or NetCDF file into plain arrays (no validation yet)."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}
    if path.suffix in (".nc", ".nc4", ".netcdf"):
        try:
            import xarray as xr
        except ImportError as error:
            raise ImportFormatError(
                "NetCDF needs xarray: pip install 'afriflood[geo]' (or save as .npz)"
            ) from error
        ds = xr.open_dataset(path)
        out = {k: ds[k].values for k in ds.data_vars}
        for c in ("lat", "lon", "time", *(f"dates_{s}" for s in SOURCES)):
            if c in ds.coords:
                out[c] = ds[c].values
        for alt, name in (("latitude", "lat"), ("longitude", "lon")):
            if alt in ds.coords and name not in out:
                out[name] = ds[alt].values
        return out
    raise ImportFormatError(f"unsupported file type {path.suffix!r}: use .npz or .nc")


def _dates(a) -> list[date]:
    a = np.asarray(a)
    if np.issubdtype(a.dtype, np.datetime64):
        return [d.astype("datetime64[D]").astype(date) for d in a]
    return [datetime.fromisoformat(str(s)[:10]).date() for s in a]


# ----------------------------------------------------------------------------- import
def import_user_data(
    data: dict[str, np.ndarray],
    basin_id: str,
    raw_root: str | Path,
    name: str | None = None,
) -> Path:
    """Validate user arrays and write them in the raw extraction layout.

    Returns the raw directory (``<raw_root>/<basin_id>``), ready for
    :func:`afriflood.datasets.real.build_real_cube`.
    """
    from afriflood.datasets.earthengine import Grid, metadata
    from afriflood.datasets.synthetic import d8_routing

    need = ("lat", "lon", "time", "rain", "elevation")
    missing = [k for k in need if k not in data]
    if missing:
        raise ImportFormatError(f"missing variables: {', '.join(missing)}")
    lat = np.asarray(data["lat"], np.float64)
    lon = np.asarray(data["lon"], np.float64)
    H, W = len(lat), len(lon)
    if H * W > MAX_CELLS:
        raise ImportFormatError(
            f"grid {H}x{W} is too large (max {MAX_CELLS} cells): crop or coarsen"
        )
    if H < 8 or W < 8:
        raise ImportFormatError("grid must be at least 8x8 cells")
    res = float(np.median(np.abs(np.diff(lon))))
    if not (
        np.allclose(np.abs(np.diff(lon)), res, rtol=1e-3)
        and np.allclose(np.abs(np.diff(lat)), res, rtol=1e-3)
    ):
        raise ImportFormatError("lat/lon must be a regular grid with equal spacing")
    if np.any(np.diff(lon) <= 0):
        raise ImportFormatError("lon must increase")
    flip = lat[0] < lat[-1]  # store north-up (row 0 = north)

    def grid2(x, key):
        x = np.asarray(x, np.float32)
        if x.shape[-2:] != (H, W):
            raise ImportFormatError(
                f"{key} has shape {x.shape}, expected (..., {H}, {W})"
            )
        return x[..., ::-1, :] if flip else x

    rain = grid2(data["rain"], "rain")
    days = _dates(data["time"])
    if rain.shape[0] != len(days):
        raise ImportFormatError("rain and time lengths differ")
    if len(set(days)) != len(days):
        raise ImportFormatError("duplicate dates in time")
    elev = grid2(data["elevation"], "elevation")
    if not np.isfinite(elev).all():
        raise ImportFormatError("elevation must be finite everywhere (fill gaps first)")
    if "flow_acc" in data:
        acc = grid2(data["flow_acc"], "flow_acc")
    else:
        acc = d8_routing(elev.astype(np.float64))[1].reshape(H, W).astype(np.float32)
    zeros = np.zeros((H, W), np.float32)
    perm = (
        grid2(data["permanent_water"], "permanent_water")
        if "permanent_water" in data
        else zeros
    )
    built = grid2(data["built_up"], "built_up") if "built_up" in data else zeros

    sources = {}
    for s in SOURCES:
        if f"water_{s}" not in data:
            continue
        if f"dates_{s}" not in data:
            raise ImportFormatError(f"water_{s} needs dates_{s}")
        w = np.clip(np.nan_to_num(grid2(data[f"water_{s}"], f"water_{s}")), 0, 1)
        o = (
            np.clip(np.nan_to_num(grid2(data[f"observed_{s}"], f"observed_{s}")), 0, 1)
            if f"observed_{s}" in data
            else np.ones_like(w)
        )
        d = _dates(data[f"dates_{s}"])
        if not (len(d) == len(w) == len(o)):
            raise ImportFormatError(
                f"dates_{s}, water_{s}, observed_{s} lengths differ"
            )
        if len(set(d)) != len(d):
            raise ImportFormatError(
                f"duplicate dates in dates_{s}: merge same-day maps first"
            )
        sources[s] = (w * o, o, d)  # water only counts where observed
    if "s1" not in sources:
        raise ImportFormatError(
            "at least one label source is required: water_s1 + dates_s1"
        )

    top = float(lat.max() + res / 2)
    grid = Grid(
        west=float(lon[0] - res / 2),
        south=float(lat.min() - res / 2),
        east=float(lon[-1] + res / 2),
        north=top,
        res=res,
    )
    out = Path(raw_root) / basin_id
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out / "static.npz",
        elevation=elev,
        cond_dem_min=elev,
        flow_acc_max=acc,
        permanent_water=perm,
        water_occurrence=perm * 100,
        built_up=built,
    )
    years = sorted({d.year for d in days})
    for y in years:
        idx = [i for i, d in enumerate(days) if d.year == y]
        parts = {
            "rain": rain[idx],
            "rain_days": np.array([days[i].isoformat() for i in idx]),
        }
        for s in SOURCES:
            if s in sources:
                w, o, d = sources[s]
                j = [i for i, dd in enumerate(d) if dd.year == y]
                parts[f"{s}_water"] = w[j].astype(np.float16)
                parts[f"{s}_obs"] = o[j].astype(np.float16)
                parts[f"{s}_days"] = np.array(
                    [d[i].isoformat() for i in j], dtype="<U10"
                )
            else:
                parts[f"{s}_water"] = np.zeros((0, H, W), np.float16)
                parts[f"{s}_obs"] = np.zeros((0, H, W), np.float16)
                parts[f"{s}_days"] = np.array([], dtype="<U10")
        np.savez_compressed(out / f"{y}.npz", **parts)
    for old in out.glob("[0-9][0-9][0-9][0-9].npz"):  # a re-import replaces old years
        if int(old.stem) not in years:
            old.unlink()
    manifest = metadata(
        grid,
        region=basin_id,
        name=name or basin_id,
        source="user",
        sources=sorted(sources),
    )
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return out


def build_basin(
    raw_dir: str | Path,
    out_dir: str | Path,
    basin_id: str,
    name: str | None = None,
    screen_false_alarms: bool = False,
    hand_max: float | None = 15.0,
) -> list[str]:
    """Raw layout -> ``<out_dir>/<basin_id>-real-<source>.npz`` (+ JSON) per label source.

    User labels are trusted by default (``screen_false_alarms=False``); the
    Earth Engine radar screen is only meant for the automatic S1 rule.
    """
    from afriflood.datasets.real import build_real_cube, load_raw

    raw = load_raw(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    built = []
    for s in SOURCES:
        if len(raw["sensors"][s]["day"]) == 0:
            continue
        c = build_real_cube(
            raw,
            sensor=s,
            hand_max=hand_max,
            max_false_alarm=0.01 if screen_false_alarms else None,
            region_name=basin_id,
        )
        c.meta["name"] = name or raw["manifest"].get("name") or basin_id
        c.meta["source"] = raw["manifest"].get("source", c.meta.get("source"))
        path = out_dir / f"{basin_id}-real-{s}.npz"
        c.save(path)
        path.with_suffix(".json").write_text(json.dumps(c.meta, indent=2, default=str))
        built.append(s)
    return built


# ----------------------------------------------------------------------------- example
def write_example(
    path: str | Path, n_days: int = 365, size: int = 32, seed: int = 3
) -> Path:
    """A small, valid input file to copy the format from (synthetic values)."""
    from afriflood.datasets.synthetic import ARCHETYPES, make_synthetic_cube

    arch = next(a for a in ARCHETYPES if a.name == "sudanian")
    c = make_synthetic_cube(
        n_days=n_days, size=size, seed=seed, archetypes=(arch,), held_out=()
    )
    t0 = np.datetime64("2023-01-01")
    time = t0 + np.arange(n_days)
    every = np.arange(0, n_days, 6)  # a flood map every 6 days
    res = 0.01
    # open sea at 0°N 0°E: synthetic values must never look like a real place
    lat = size * res - res * (np.arange(size) + 0.5)
    lon = res * (np.arange(size) + 0.5)
    obs = c.obs_mask[0, every].astype(np.float32)
    path = Path(path)
    np.savez_compressed(
        path,
        lat=lat,
        lon=lon,
        time=time.astype(str),
        rain=c.rain_obs[0].astype(np.float32),
        elevation=(200 + 50 * c.static[0, 0]).astype(np.float32),
        built_up=np.zeros((size, size), np.float32),
        dates_s1=time[every].astype(str),
        water_s1=c.flood[0, every].astype(np.float32) * obs,
        observed_s1=obs,
    )
    return path


__all__ = ["build_basin", "import_user_data", "read_user_file", "write_example"]
