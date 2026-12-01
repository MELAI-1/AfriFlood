"""Sentinel-1 vs Sentinel-2 flood labels on real data: the optical label bias.

S1 (C-band radar) sees through clouds; S2 (optical) does not. Clouds come with
rain, and rain comes before floods, so optical labels are missing *not at random*
exactly when floods happen. This module quantifies that on one EE extraction:

1. coverage: how often each sensor actually observes a cell, by month;
2. MNAR: P(observed | acquisition) as a function of recent CHIRPS rain;
3. agreement on near-coincident acquisitions (|dt| <= 1 day), both observed;
4. optical miss rate: of S1-detected flood cell-days, the share S2 never observes
   within +-k days, or observes but calls dry, stratified by recent rain;
5. benchmark-label impact: of 7-day S1-positive windows, how S2 labels them.

S1 months flagged unreliable by the S1-only false-alarm check are left out of
every S1-referenced statistic (they are not flood signal; see ``real.py``).
"""

from __future__ import annotations

from datetime import date

import numpy as np

from afriflood.datasets.cube import HORIZONS, window_labels
from afriflood.datasets.real import (
    SENSORS,
    false_alarm_by_month,
    month_of,
    region_hand,
    sensor_labels,
)

RAIN_BINS = (0.0, 1.0, 5.0, 20.0, np.inf)  # 3-day CHIRPS accumulation, mm
RAIN_LABELS = ("<1 mm", "1-5 mm", "5-20 mm", ">=20 mm")
WET_MONTHS = (6, 7, 8, 9, 10)  # Bénoué; equals flood_season() there


def flood_season(raw: dict, n_months: int = 5) -> tuple[int, ...]:
    """The ``n_months`` calendar months with the most CHIRPS rain over the month
    and the one before (floods lag rain by routing). Not necessarily consecutive,
    so bimodal regimes are handled. On the Bénoué this gives June–October."""
    m = month_of(raw, np.arange(raw["n_days"]))
    with np.errstate(invalid="ignore"):
        mr = np.array([np.nanmean(raw["rain"][m == k]) for k in range(1, 13)])
    lagged = mr + np.roll(mr, 1)
    return tuple(sorted(int(k) + 1 for k in np.argsort(-lagged)[:n_months]))


def _rain3(raw: dict, days: np.ndarray) -> np.ndarray:
    """CHIRPS accumulation over day-2..day at each cell, (len(days), H, W)."""
    r = np.nan_to_num(raw["rain"], nan=0.0)
    if len(days) == 0:
        return np.zeros((0, *r.shape[1:]), r.dtype)
    return np.stack([r[max(d - 2, 0) : d + 1].sum(0) for d in days])


def _bin(x: np.ndarray) -> np.ndarray:
    return np.digitize(x, RAIN_BINS[1:-1])


def compare_sensors(
    raw: dict,
    cubes: dict | None = None,
    max_false_alarm: float = 0.01,
    windows: tuple[int, ...] = (1, 3, 5),
    wet_months: tuple[int, ...] | None = None,
    **label_kw,
) -> dict:
    WET_MONTHS = flood_season(raw) if wet_months is None else tuple(wet_months)
    hand = region_hand(raw)
    lab, rel = {}, {}
    for s in SENSORS:
        f, o = sensor_labels(raw, s, hand=hand, **label_kw)
        days = raw["sensors"][s]["day"]
        months = month_of(raw, days)
        fa_kw = {k: v for k, v in label_kw.items() if k != "hand_max"}
        fa = false_alarm_by_month(raw, s, hand=hand, **fa_kw)
        bad = [int(m) + 1 for m in np.flatnonzero(fa > max_false_alarm)]
        lab[s] = {"flood": f, "obs": o, "day": days, "month": months, "false_alarm": fa}
        rel[s] = ~np.isin(months, bad)
        lab[s]["unreliable_months"] = bad
    s1_ok_season = [m for m in WET_MONTHS if m not in lab["s1"]["unreliable_months"]]
    out: dict = {
        "wet_months": list(WET_MONTHS),
        "unreliable_months": {s: lab[s]["unreliable_months"] for s in SENSORS},
        # S1 is a usable reference only if >= 3 of the 5 flood-season months pass
        # the S1-only false-alarm screen (rule fixed before any S2 result was seen)
        "s1_reliable_flood_season_months": s1_ok_season,
        "s1_reference_valid": len(s1_ok_season) >= 3,
    }
    out["false_alarm_by_month"] = {
        s: lab[s]["false_alarm"].round(5).tolist() for s in SENSORS
    }

    # 1. coverage by month -------------------------------------------------------
    T = raw["n_days"]
    all_months = month_of(raw, np.arange(T))
    cov = {}
    for s in SENSORS:
        L = lab[s]
        rows = []
        for m in range(1, 13):
            k = L["month"] == m
            n_cal = (all_months == m).sum()
            n_obs = L["obs"][k].sum()
            rows.append(
                {
                    "month": m,
                    "acq_per_month": float(k.sum() / (n_cal / 30.4)),
                    "obs_frac_per_acq": float(L["obs"][k].mean()) if k.any() else 0.0,
                    "cell_days_observed_frac": float(L["obs"][k].sum(0).mean() / n_cal),
                    "flood_rate_given_obs": float(L["flood"][k].sum() / max(n_obs, 1)),
                    "reliable": bool(rel[s][k].all()) if k.any() else True,
                }
            )
        cov[s] = rows
    out["coverage_by_month"] = cov
    t0 = raw["start"].toordinal()
    out["dates_per_year"] = {
        s: {
            str(y): int(
                sum(date.fromordinal(t0 + int(d)).year == y for d in lab[s]["day"])
            )
            for y in raw["years"]
        }
        for s in SENSORS
    }

    # 2. MNAR: observation probability vs recent rain ---------------------------
    mnar = {}
    for s in SENSORS:
        L = lab[s]
        b = _bin(_rain3(raw, L["day"]))
        mnar[s] = [
            {
                "rain3": RAIN_LABELS[i],
                "p_observed": (
                    float(L["obs"][b == i].mean()) if (b == i).any() else None
                ),
                "n_cell_acq": int((b == i).sum()),
            }
            for i in range(len(RAIN_LABELS))
        ]
    out["p_observed_vs_rain"] = mnar

    # 3. agreement on near-coincident pairs --------------------------------------
    s1, s2 = lab["s1"], lab["s2"]
    s2_index = {int(d): i for i, d in enumerate(s2["day"])}
    agree = {"wet": np.zeros(4, np.int64), "dry": np.zeros(4, np.int64)}
    n_pairs = {"wet": 0, "dry": 0}
    for i, d in enumerate(s1["day"]):
        if not rel["s1"][i]:
            continue
        j = next((s2_index[d + k] for k in (0, -1, 1) if d + k in s2_index), None)
        if j is None:
            continue
        both = s1["obs"][i] & s2["obs"][j]
        a, b = s1["flood"][i][both], s2["flood"][j][both]
        key = "wet" if s1["month"][i] in WET_MONTHS else "dry"
        n_pairs[key] += 1
        agree[key] += [(a & b).sum(), (a & ~b).sum(), (~a & b).sum(), (~a & ~b).sum()]
    out["paired_agreement"] = {}
    for key, (tp, s1o, s2o, tn) in agree.items():
        out["paired_agreement"][key] = {
            "n_date_pairs": n_pairs[key],
            "both_observed_cells": int(tp + s1o + s2o + tn),
            "both_flood": int(tp),
            "s1_only": int(s1o),
            "s2_only": int(s2o),
            "iou": float(tp / max(tp + s1o + s2o, 1)),
            "s2_recall_of_s1": float(tp / max(tp + s1o, 1)),
            "s1_recall_of_s2": float(tp / max(tp + s2o, 1)),
        }

    # 4. optical miss rate of S1-detected floods ---------------------------------
    T_days = raw["n_days"]
    H, W = s1["flood"].shape[1:]
    s2_obs_d = np.zeros((T_days, H, W), bool)
    s2_fl_d = np.zeros((T_days, H, W), bool)
    s2_obs_d[s2["day"]] = s2["obs"]
    s2_fl_d[s2["day"]] = s2["flood"]
    keep = rel["s1"]
    rain_b = _bin(_rain3(raw, s1["day"][keep]))
    fl = s1["flood"][keep]
    months = s1["month"][keep]
    miss = {}
    for k in windows:
        seen = np.zeros_like(fl)
        wet = np.zeros_like(fl)
        for n, d in enumerate(s1["day"][keep]):
            lo, hi = max(d - k, 0), min(d + k + 1, T_days)
            seen[n] = s2_obs_d[lo:hi].any(0)
            wet[n] = s2_fl_d[lo:hi].any(0)
        rows = []
        for name, sel in (
            [("all", np.ones(len(fl), bool))]
            + [(RAIN_LABELS[i], None) for i in range(len(RAIN_LABELS))]
            + [
                ("wet season", np.isin(months, WET_MONTHS)),
                ("dry season", ~np.isin(months, WET_MONTHS)),
            ]
        ):
            if sel is None:
                m = fl & (rain_b == RAIN_LABELS.index(name))
            else:
                m = fl & sel[:, None, None]
            n = int(m.sum())
            rows.append(
                {
                    "stratum": name,
                    "s1_flood_cell_days": n,
                    "s2_unobserved": float((m & ~seen).sum() / max(n, 1)),
                    "s2_observed_dry": float((m & seen & ~wet).sum() / max(n, 1)),
                    "s2_detected": float((m & wet).sum() / max(n, 1)),
                }
            )
        miss[f"+-{k}d"] = rows
    out["optical_miss_of_s1_floods"] = miss

    # 5. benchmark labels: 7-day windows ------------------------------------------
    if cubes is not None:
        c1, c2 = cubes["s1"], cubes["s2"]
        hi = HORIZONS.index(7)
        cnt = {"s1_pos": 0, "s2_pos": 0, "s2_neg_usable": 0, "s2_unusable": 0}
        s2_pos_any = 0
        issue = c1.valid_issue_days()
        doy_m = month_of(raw, issue)
        for d in issue[np.isin(doy_m, WET_MONTHS)]:
            a = window_labels(c1, 0, int(d))
            b = window_labels(c2, 0, int(d))
            p = a["y_obs"][hi] > 0
            cnt["s1_pos"] += int(p.sum())
            cnt["s2_pos"] += int((p & (b["y_obs"][hi] > 0)).sum())
            cnt["s2_neg_usable"] += int(
                (p & (b["y_obs"][hi] == 0) & (b["m_obs"][hi] > 0)).sum()
            )
            cnt["s2_unusable"] += int((p & (b["m_obs"][hi] == 0)).sum())
            s2_pos_any += int((b["y_obs"][hi] > 0).sum())
        n = max(cnt["s1_pos"], 1)
        out["window7_wet_season"] = {
            **cnt,
            "s2_pos_total": s2_pos_any,
            "frac_s2_positive": cnt["s2_pos"] / n,
            "frac_s2_negative": cnt["s2_neg_usable"] / n,
            "frac_s2_unobserved": cnt["s2_unusable"] / n,
            "naive_s2_false_negative": (cnt["s2_neg_usable"] + cnt["s2_unusable"]) / n,
        }
    return out
