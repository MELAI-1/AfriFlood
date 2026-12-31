"""Validate the satellite flood labels against Copernicus EMS rapid-mapping maps.

    python scripts/validate_ems.py        # -> docs/ems_validation.{json,md}

Basins and maps are listed in PRODUCTS; the four basins added for their EMS maps
are described in docs/basins_ems.md. A basin whose cube is not built yet is
reported as such.

Reference: flood-extent polygons that Copernicus EMS Rapid Mapping delineated
by hand-checked, semi-automatic extraction from mostly commercial radar
(COSMO-SkyMed, RADARSAT-2) at 3-10 m. The vector packages are downloaded once
into data/raw/ems/<product>/ (not tracked; see docs/ems_validation.md for the
list and links). Products whose post-event image is Sentinel-1 itself are kept,
but reported as a same-sensor check, not as independent validation.

Rules, fixed before any score was computed:

- each EMS map is compared with our label on the nearest day, within +-3 days,
  on which our sensor observed at least MIN_CELLS of the analysed cells; only
  the cells it observed that day are scored. (Amended after seeing coverage and
  the first score: the earlier rule asked for half of the analysed cells, which
  a single Sentinel-1 swath never reaches here.)
- the EMS polygons of that map's newest post-event image are rasterised on our
  0.01 deg grid as an area fraction; a cell counts as flooded when at least 10%
  of it is (our labels' minimum excess water is also 0.1); a sensitivity run
  uses 50%;
- only cells at least 90% inside the analysed area (AOI x image footprint,
  minus "not analysed" zones) are scored;
- Sentinel-2 is scored the same way where it saw the ground.

Post-hoc diagnostic (added after the first scores): EMS counts water already
present on its pre-event images (rivers in the rainy season) as hydrography,
not flood, while our labels subtract only permanent water. ``vs_any_water``
scores against EMS flood plus that pre-event water.
"""

from __future__ import annotations

import datetime as dt
import json
import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/ems"
RES = 0.01  # every basin grid, see datasets/earthengine.py
NY, NX = 120, 140
START = dt.date(2015, 1, 1)
MAX_GAP = 3
FLOOD_FRAC = 0.10
COVER_MIN = 0.90
MIN_CELLS = 30
FLOOD_FRAC_SENS = 0.50

# product folder prefix: (basin, zone name)
PRODUCTS = {
    "EMSR561_AOI02_DEL_PRODUCT": ("shire", "Bangula"),
    "EMSR561_AOI03_DEL_PRODUCT": ("shire", "Nsanje"),
    "EMSR654_AOI02_DEL_PRODUCT": ("shire", "Mutarara"),
    "EMSR654_AOI02_DEL_MONIT01": ("shire", "Mutarara"),
    "EMSR654_AOI02_DEL_MONIT02": ("shire", "Mutarara"),
    "EMSR654_AOI02_DEL_MONIT03": ("shire", "Mutarara"),
    "EMSR404_AOI01_DEL_PRODUCT": ("shabelle", "Beledweyne"),
    "EMSR314_01PATEGI_01DELINEATION_MAP": ("niger_lokoja", "Pategi"),
    "EMSR314_02LOKOJA_01DELINEATION_MAP": ("niger_lokoja", "Lokoja"),
    "EMSR470_AOI01_DEL_PRODUCT": ("oti", "Oti River"),
    "EMSR339_03BEIRANW_01DELINEATION_MAP": ("pungwe_buzi", "Beira NW"),
    "EMSR346_03BEIRA_01DELINEATION_MAP": ("pungwe_buzi", "Beira"),
    "EMSR348_03BEIRA_01DELINEATION_MAP": ("pungwe_buzi", "Beira"),
    "EMSR348_05MAFAMBISSE_01DELINEATION_MONIT03": ("pungwe_buzi", "Mafambisse"),
    "EMSR495_AOI01_DEL_PRODUCT": ("lower_limpopo", "Limpopo Mouth"),
    "EMSR650_AOI03_DEL_PRODUCT": ("lower_limpopo", "Bilene"),
}
# layer name in the current EMS format -> name in the 2018-2019 format
OLD_NAMES = {
    "source": "source",
    "areaOfInterestA": "area_of_interest_a",
    "imageFootprintA": "image_footprint_a",
    "hydrographyA": "hydrography_a",
    "observedEventA": "observed_event_a",
}


def url(prefix: str) -> str:
    return f"https://mapping.emergency.copernicus.eu/activations/{prefix[:7]}/"


def read_dbf(path: Path) -> list[dict]:
    b = path.read_bytes()
    n, hl, rl = struct.unpack("<xxxxIHH", b[:12])
    fields, i = [], 32
    while b[i] != 0x0D:
        fields.append((b[i : i + 11].split(b"\0")[0].decode(), b[i + 16]))
        i += 32
    rows = []
    for r in range(n):
        o, rec = hl + r * rl + 1, {}
        for name, ln in fields:
            rec[name] = b[o : o + ln].decode("latin1").strip()
            o += ln
        rows.append(rec)
    return rows


def _one(folder: Path, kind: str, ext: str = "json") -> Path:
    """A layer file, in the current (``*_<kind>_r1_v<n>.json``) or the 2018-2019
    (``*_<old_kind>.shp``) EMS format."""
    old_ext = "dbf" if ext == "dbf" else "shp"
    for pat in (f"*_{kind}_r1_v*.{ext}", f"*_{OLD_NAMES[kind]}.{old_ext}"):
        hit = sorted(folder.rglob(pat))
        if hit:
            return hit[0]
    raise FileNotFoundError(f"{folder.name}: no {kind} layer")


def post_event_source(folder: Path) -> dict:
    """The newest post-event image of a product: id, sensor, date."""
    rows = [
        r
        for r in read_dbf(_one(folder, "source", "dbf"))
        if r.get("eventphase") == "Post-event"
    ]
    for r in rows:
        r["date"] = dt.datetime.strptime(r["src_date"], "%d/%m/%Y").date()
    return max(rows, key=lambda r: (r["date"], int(r["src_id"])))


def rasterise(folder: Path, src_id: str, west: float, north: float):
    """Flood fraction and analysed-area fraction per grid cell, plus the cell window."""
    import geopandas as gpd
    from shapely.geometry import box
    from shapely.ops import unary_union

    def layer(kind):
        return gpd.read_file(_one(folder, kind)).to_crs(4326)

    aoi = unary_union(layer("areaOfInterestA").geometry)
    fp = layer("imageFootprintA")
    fp["or_src_id"] = fp["or_src_id"].astype(str)
    seen = unary_union(
        fp[(fp.or_src_id == src_id) & (fp.obj_type == "Image Footprint")].geometry
    )
    gap = fp[(fp.or_src_id == src_id) & fp.obj_type.str.startswith("Not Analysed")]
    analysed = aoi.intersection(seen)
    if len(gap):
        analysed = analysed.difference(unary_union(gap.geometry))
    try:
        hyd = unary_union(layer("hydrographyA").geometry)
    except FileNotFoundError:  # some maps have no pre-event water layer
        hyd = None
    ev = layer("observedEventA")
    ev = ev[ev["dmg_src_id"].astype(str) == src_id]
    flood = unary_union(ev.geometry).intersection(analysed) if len(ev) else None
    x0, y0, x1, y1 = aoi.bounds
    # clipped to our grid: only the part of the AOI inside the basin box is scored
    c0, c1 = max(0, int((x0 - west) / RES)), min(NX, int(np.ceil((x1 - west) / RES)))
    r0, r1 = max(0, int((north - y1) / RES)), min(NY, int(np.ceil((north - y0) / RES)))
    if r1 <= r0 or c1 <= c0:
        raise ValueError(
            f"{folder.name}: the area of interest is outside the basin box"
        )
    shape = (r1 - r0, c1 - c0)
    ff, cov, hf = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    for i in range(shape[0]):
        for j in range(shape[1]):
            cw = west + (c0 + j) * RES
            cn = north - (r0 + i) * RES
            cell = box(cw, cn - RES, cw + RES, cn)
            a = cell.area
            cov[i, j] = cell.intersection(analysed).area / a
            if flood is not None:
                ff[i, j] = cell.intersection(flood).area / a
            if hyd is not None:
                hf[i, j] = cell.intersection(hyd).area / a
    return ff, cov, hf, (r0, r1, c0, c1)


def score(ours: np.ndarray, ref: np.ndarray) -> dict:
    tp = int((ours & ref).sum())
    fp = int((ours & ~ref).sum())
    fn = int((~ours & ref).sum())
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    return {
        "cells": int(ours.size),
        "ems_flooded": int(ref.sum()),
        "ours_flooded": int(ours.sum()),
        "precision": prec,
        "recall": rec,
        "f1": f1,
    }


def main() -> None:
    from afriflood.datasets.earthengine import REGIONS

    out = []
    for prefix, (basin, zone) in PRODUCTS.items():
        folder = next(RAW.glob(f"{prefix}*_vector"), None)
        paths = {s: ROOT / f"data/processed/{basin}-real-{s}.npz" for s in ("s1", "s2")}
        if folder is None or not all(p.exists() for p in paths.values()):
            why = "EMS package missing" if folder is None else "cube not built yet"
            print(f"{prefix}: skipped ({why})")
            continue
        cubes = {s: np.load(p, mmap_mode="r") for s, p in paths.items()}
        g = REGIONS[basin]
        src = post_event_source(folder)
        ff, cov, hf, (r0, r1, c0, c1) = rasterise(
            folder, src["src_id"], g.west, g.north
        )
        inside = cov >= COVER_MIN
        ref = ff >= FLOOD_FRAC
        d0 = (src["date"] - START).days
        row = {
            "product": prefix,
            "basin": basin,
            "aoi": zone,
            "activation": url(prefix),
            "ems_sensor": src["source_nam"],
            "ems_date": src["date"].isoformat(),
            "independent_of_s1": src["source_nam"] != "Sentinel-1",
            "analysed_cells": int(inside.sum()),
            "ems_flooded_cells": int((ref & inside).sum()),
        }
        for s, z in cubes.items():
            obs, fl = z["obs_mask"][0], z["flood"][0]
            best = None
            for gap in sorted(range(-MAX_GAP, MAX_GAP + 1), key=abs):
                d = d0 + gap
                o = np.asarray(obs[d, r0:r1, c0:c1]) & inside
                if o.sum() >= MIN_CELLS:
                    best = (gap, d, o)
                    break
            seen_any = max(
                (
                    float(
                        (np.asarray(obs[d0 + g, r0:r1, c0:c1]) & inside).sum()
                        / max(inside.sum(), 1)
                    )
                    for g in range(-MAX_GAP, MAX_GAP + 1)
                ),
                default=0.0,
            )
            row[s] = {"best_share_of_cells_seen_within_3d": round(seen_any, 3)}
            if best is None:
                row[s]["compared"] = False
                continue
            gap, d, o = best
            ours = np.asarray(fl[d, r0:r1, c0:c1]).astype(bool)
            row[s] |= {
                "compared": True,
                "day_gap": gap,
                "date": (START + dt.timedelta(days=d)).isoformat(),
            }
            row[s] |= score(ours[o], ref[o])
            row[s]["sensitivity_ems_frac_0.5"] = score(
                ours[o], (ff >= FLOOD_FRAC_SENS)[o]
            )
            row[s]["vs_any_water"] = score(ours[o], ((ff + hf) >= FLOOD_FRAC)[o])
        out.append(row)
        print(json.dumps(row))
    (ROOT / "docs/ems_validation.json").write_text(json.dumps(out, indent=2) + "\n")
    (ROOT / "docs/ems_validation.md").write_text(report(out))


def _p(x) -> str:
    return "–" if x is None else f"{100 * x:.0f}%"


def report(rows: list[dict]) -> str:
    L = [
        "# Labels against Copernicus EMS flood maps",
        "",
        "Generated by `scripts/validate_ems.py` from docs/ems_validation.json. The",
        "EMS vector packages are not redistributed; download them from the",
        "activation pages below into `data/raw/ems/` to rerun.",
        "",
        "Rules (in the script): nearest day within ±3 days on which our sensor saw at",
        "least 30 analysed cells; an EMS cell is flooded when ≥10% of it is. Precision",
        "and recall are those of our 1 km label against EMS, on the cells our sensor saw.",
        "",
        "| Basin | Zone | EMS image | Ours | Gap | Cells | Precision | Recall | Precision, any water | Recall, any water |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        for s in ("s1", "s2"):
            x = r[s]
            ems = f"{r['ems_sensor']} {r['ems_date']}" + (
                "" if r["independent_of_s1"] else " (same sensor)"
            )
            if not x.get("compared"):
                L.append(
                    f"| {r['basin']} | {r['aoi']} | {ems} | {s.upper()} | – | not seen (best {x['best_share_of_cells_seen_within_3d']:.0%} of cells within ±3 d) | | | | |"
                )
                continue
            w = x["vs_any_water"]
            L.append(
                f"| {r['basin']} | {r['aoi']} | {ems} | {s.upper()} | {x['day_gap']:+d} d | {x['cells']} | {_p(x['precision'])} | {_p(x['recall'])} | {_p(w['precision'])} | {_p(w['recall'])} |"
            )
    L += [
        "",
        '"Any water" adds the water EMS mapped on its pre-event images (rivers in the',
        "rainy season), which EMS does not call flood but our labels do, since they",
        "subtract only permanent water. This comparison was added after the first",
        "scores, as a diagnostic.",
        "",
        "EMS maps: © European Union, Copernicus Emergency Management Service.",
        "",
        "Activations: "
        + ", ".join(sorted({f"[{r['product'][:7]}]({r['activation']})" for r in rows}))
        + ".",
        "",
    ]
    return "\n".join(L)


if __name__ == "__main__":
    main()
