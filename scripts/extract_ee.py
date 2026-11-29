"""Extract AfriFlood inputs and labels from Google Earth Engine, year by year.

    python scripts/extract_ee.py --project <ee-project> --region benoue \
        --start-year 2015 --end-year 2025

Writes ``data/raw/ee/<region>/static.npz`` and ``<year>.npz`` (CHIRPS daily rain,
Sentinel-1 and Sentinel-2 water/observed fractions per acquisition date), plus a
``manifest.json`` with asset IDs, grid, and retrieval time. Already extracted
years are skipped, so the script can be re-run after an interruption.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from afriflood.datasets import earthengine as E


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--region", default="benoue", choices=sorted(E.REGIONS))
    ap.add_argument("--start-year", type=int, default=2015)
    ap.add_argument("--end-year", type=int, default=2025)
    ap.add_argument("--out", default="data/raw/ee")
    args = ap.parse_args()

    import ee

    ee.Initialize(project=args.project)
    grid = E.REGIONS[args.region]
    out = Path(args.out) / args.region
    out.mkdir(parents=True, exist_ok=True)
    (out / "manifest.json").write_text(
        json.dumps(E.metadata(grid, region=args.region), indent=2)
    )

    if not (out / "static.npz").exists():
        t = time.time()
        np.savez_compressed(out / "static.npz", **E.static_layers(grid))
        print(f"static done ({time.time() - t:.0f}s)", flush=True)

    for year in range(args.start_year, args.end_year + 1):
        path = out / f"{year}.npz"
        if path.exists():
            print(f"{year} already extracted", flush=True)
            continue
        t = time.time()
        a, b = f"{year}-01-01", f"{year + 1}-01-01"
        rain, rain_days = E.chirps_daily(grid, a, b)
        parts = {"rain": rain, "rain_days": np.array(rain_days)}
        for sensor in ("s1", "s2"):
            ws, os_, ds = [], [], []
            for m in range(1, 13):  # monthly chunks keep each request small
                m0 = f"{year}-{m:02d}-01"
                m1 = f"{year + 1}-01-01" if m == 12 else f"{year}-{m + 1:02d}-01"
                w, o, d = E.daily_labels(grid, sensor, m0, m1)
                ws.append(w)
                os_.append(o)
                ds += d
            parts[f"{sensor}_water"] = np.concatenate(ws).astype(np.float16)
            parts[f"{sensor}_obs"] = np.concatenate(os_).astype(np.float16)
            parts[f"{sensor}_days"] = np.array(ds)
        tmp = path.with_name(f".{year}.tmp.npz")
        np.savez_compressed(tmp, **parts)
        tmp.replace(path)
        print(
            f"{year}: rain {rain.shape[0]} d, S1 {len(parts['s1_days'])} dates, "
            f"S2 {len(parts['s2_days'])} dates ({time.time() - t:.0f}s)",
            flush=True,
        )


if __name__ == "__main__":
    main()
