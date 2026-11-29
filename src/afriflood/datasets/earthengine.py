"""Google Earth Engine extraction of real AfriFlood inputs and labels.

Everything is computed server-side by Earth Engine and pulled as NumPy arrays on
a fixed lat/lon analysis grid (``ee.data.computePixels``), so nothing heavier
than the final grids is downloaded. Requires ``earthengine-api`` and an
authenticated, Earth-Engine-registered Cloud project::

    import ee; ee.Initialize(project="<your-project>")

Sources (asset IDs are recorded in each output's metadata):

- static: Copernicus DEM GLO-30, HydroSHEDS flow accumulation and conditioned
  DEM (drainage graph), JRC Global Surface Water (permanent water), ESA
  WorldCover (built-up fraction);
- rainfall: CHIRPS daily;
- labels: Sentinel-1 GRD (radar, cloud-independent) and Sentinel-2 L2A
  (optical, cloud-masked) water fractions per acquisition date, each with its
  own observation mask. The pair is what lets us measure optical label bias on
  real data.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from datetime import date, datetime, timezone

import numpy as np

ASSETS = {
    "dem": "COPERNICUS/DEM/GLO30_2024_1",
    "flow_acc": "WWF/HydroSHEDS/15ACC",
    "cond_dem": "WWF/HydroSHEDS/03CONDEM",
    "gsw": "JRC/GSW1_4/GlobalSurfaceWater",
    "worldcover": "ESA/WorldCover/v200",
    "chirps": "UCSB-CHG/CHIRPS/DAILY",
    "s1": "COPERNICUS/S1_GRD",
    "s2": "COPERNICUS/S2_SR_HARMONIZED",
}


@dataclass(frozen=True)
class Grid:
    """Regular lat/lon grid (EPSG:4326), north-up."""

    west: float
    south: float
    east: float
    north: float
    res: float = 0.01  # degrees (~1.1 km at the equator)

    @property
    def shape(self) -> tuple[int, int]:
        return (
            int(round((self.north - self.south) / self.res)),
            int(round((self.east - self.west) / self.res)),
        )

    @property
    def transform(self) -> list[float]:
        return [self.res, 0, self.west, 0, -self.res, self.north]

    def geometry(self):
        import ee

        return ee.Geometry.Rectangle([self.west, self.south, self.east, self.north])

    def projection(self):
        import ee

        return ee.Projection("EPSG:4326", self.transform)


REGIONS = {
    # Benue (Bénoué) river around Garoua and downstream of Lagdo dam, N. Cameroon
    "benoue": Grid(12.8, 8.8, 14.2, 10.0),
}


def _ee():
    import ee

    return ee


def fetch(image, grid: Grid, retries: int = 4, max_bands: int = 96) -> np.ndarray:
    """Pull ``image`` on ``grid`` as a ``(bands, H, W)`` float32 array (NaN = masked).

    Large band stacks are split into several requests with short band names (the
    NumPy response header grows with the number and length of band names).
    """
    ee = _ee()
    n = image.bandNames().size().getInfo()
    parts = []
    for i in range(0, n, max_bands):
        k = min(max_bands, n - i)
        sub = image.select(list(range(i, i + k))).rename([f"b{j}" for j in range(k)])
        parts.append(_fetch_one(sub, grid, retries))
    return np.concatenate(parts)


def _fetch_one(image, grid: Grid, retries: int) -> np.ndarray:
    ee = _ee()
    H, W = grid.shape
    request = {
        "expression": image.toFloat(),
        "fileFormat": "NUMPY_NDARRAY",
        "grid": {
            "dimensions": {"width": W, "height": H},
            "affineTransform": dict(
                zip(
                    ["scaleX", "shearX", "translateX", "shearY", "scaleY", "translateY"],
                    grid.transform,
                    strict=True,
                )
            ),
            "crsCode": "EPSG:4326",
        },
    }
    for attempt in range(retries):
        try:
            arr = ee.data.computePixels(request)
            break
        except ee.ee_exception.EEException as exc:  # transient quota / timeout
            if attempt == retries - 1:
                raise
            time.sleep(5 * 2**attempt)
            last = exc  # noqa: F841
    names = arr.dtype.names
    out = np.stack([np.asarray(arr[n], np.float32) for n in names])
    if np.ma.isMaskedArray(arr):
        out[np.stack([np.ma.getmaskarray(arr[n]) for n in names])] = np.nan
    return out


def _fraction(mask_image, grid: Grid, max_pixels: int = 65535):
    """Area fraction of a native-resolution 0/1 image within each grid cell."""
    return mask_image.unmask(0).reduceResolution(
        ee_reducer_mean(), maxPixels=max_pixels
    ).reproject(grid.projection())


def ee_reducer_mean():
    return _ee().Reducer.mean()


# ----------------------------------------------------------------------------- static
def static_layers(grid: Grid) -> dict[str, np.ndarray]:
    ee = _ee()
    dem = ee.ImageCollection(ASSETS["dem"]).select("DEM").mosaic()
    dem = dem.setDefaultProjection(ee.Projection("EPSG:4326").atScale(30))
    cond = ee.Image(ASSETS["cond_dem"])
    acc = ee.Image(ASSETS["flow_acc"])
    gsw = ee.Image(ASSETS["gsw"]).select("occurrence").unmask(0)
    wc = ee.ImageCollection(ASSETS["worldcover"]).first().select("Map")
    stack = ee.Image.cat(
        dem.reduceResolution(ee.Reducer.mean(), maxPixels=65535)
        .reproject(grid.projection())
        .rename("elevation"),
        cond.reduceResolution(ee.Reducer.min(), maxPixels=65535)
        .reproject(grid.projection())
        .rename("cond_dem_min"),
        acc.reduceResolution(ee.Reducer.max(), maxPixels=65535)
        .reproject(grid.projection())
        .rename("flow_acc_max"),
        _fraction(gsw.gte(80), grid, 65535).rename("permanent_water"),
        gsw.reduceResolution(ee.Reducer.mean(), maxPixels=65535)
        .reproject(grid.projection())
        .rename("water_occurrence"),
        _fraction(wc.eq(50), grid, 65535).rename("built_up"),
    )
    arr = fetch(stack, grid)
    names = ["elevation", "cond_dem_min", "flow_acc_max", "permanent_water",
             "water_occurrence", "built_up"]
    return dict(zip(names, arr, strict=True))


# ----------------------------------------------------------------------------- rain
def chirps_daily(grid: Grid, start: str, end: str) -> tuple[np.ndarray, list[str]]:
    """Daily CHIRPS rainfall (mm/day) for [start, end), as ``(days, H, W)``."""
    ee = _ee()
    col = ee.ImageCollection(ASSETS["chirps"]).filterDate(start, end).select("precipitation")
    dates = col.aggregate_array("system:time_start").getInfo()
    arr = fetch(col.toBands(), grid)
    days = [datetime.fromtimestamp(t / 1000, timezone.utc).date().isoformat() for t in dates]
    return arr, days


# ----------------------------------------------------------------------------- labels
def _s1_water(img):
    ee = _ee()
    vv = img.select("VV").focalMedian(30, "circle", "meters")
    valid = vv.mask().And(img.select("angle").gt(30))
    water = vv.lt(-18).And(valid)
    return water, valid


def _s2_water(img):
    # SCL: 3 shadow, 8/9 cloud, 10 cirrus, 11 snow -> not observable
    scl = img.select("SCL")
    clear = scl.neq(3).And(scl.neq(8)).And(scl.neq(9)).And(scl.neq(10)).And(scl.neq(11))
    clear = clear.And(scl.gt(0))
    mndwi = img.normalizedDifference(["B3", "B11"])
    water = mndwi.gt(0).And(clear)
    return water, clear


def daily_labels(
    grid: Grid, sensor: str, start: str, end: str, max_dates_per_call: int = 20
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Per-acquisition-date water fraction and observed fraction on the grid.

    Returns ``water (dates, H, W)``, ``observed (dates, H, W)`` (fractions in
    [0, 1]) and the ISO dates. Images of the same day are mosaicked.
    """
    ee = _ee()
    geom = grid.geometry()
    col = ee.ImageCollection(ASSETS[sensor]).filterBounds(geom).filterDate(start, end)
    if sensor == "s1":
        col = col.filter(ee.Filter.eq("instrumentMode", "IW")).filter(
            ee.Filter.listContains("transmitterReceiverPolarisation", "VV")
        )
        fn, native_m = _s1_water, 60
    elif sensor == "s2":
        fn, native_m = _s2_water, 60
    else:
        raise ValueError("sensor must be 's1' or 's2'")
    days = sorted(
        set(
            col.aggregate_array("system:time_start")
            .map(lambda t: ee.Date(t).format("YYYY-MM-dd"))
            .getInfo()
        )
    )
    waters, obs = [], []
    for i in range(0, len(days), max_dates_per_call):
        chunk = days[i : i + max_dates_per_call]
        bands = []
        for d in chunk:
            day = col.filterDate(d, ee.Date(d).advance(1, "day"))
            pairs = day.map(lambda im: ee.Image.cat(*fn(im)).rename(["w", "o"]))
            # observed anywhere that day; mosaics lose the native projection
            mos = pairs.max().setDefaultProjection(
                ee.Projection("EPSG:4326").atScale(native_m)
            )
            bands.append(_fraction(mos.select("w"), grid, 65535).rename(f"w_{d}"))
            bands.append(_fraction(mos.select("o"), grid, 65535).rename(f"o_{d}"))
        arr = fetch(ee.Image.cat(*bands), grid)
        waters.append(arr[0::2])
        obs.append(arr[1::2])
    if not days:
        H, W = grid.shape
        return np.zeros((0, H, W), np.float32), np.zeros((0, H, W), np.float32), []
    return np.concatenate(waters), np.concatenate(obs), days


def metadata(grid: Grid, **extra) -> dict:
    return {
        "grid": asdict(grid),
        "assets": ASSETS,
        "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "retrieved_date": date.today().isoformat(),
        **extra,
    }
