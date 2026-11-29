"""Assemble the real FloodCube(s) of a region and compare S1 vs S2 labels.

    python scripts/build_real_cube.py --region benoue

Writes ``data/processed/<region>-real-{s1,s2}.npz`` (+ ``.json`` sidecar with the
label settings and provenance) and ``runs/real_<region>/label_bias.{json,md,png}``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from afriflood.datasets.real import SENSORS, build_real_cube, load_raw, region_hand
from afriflood.experiments.label_bias import RAIN_LABELS, compare_sensors

MONTHS = "JFMAMJJASOND"


def _markdown(res: dict, region: str) -> str:
    L = [f"# S1 vs S2 flood labels — {region}", ""]
    L += [
        "S1 months excluded by the S1-only false-alarm check (rate on HAND > 50 m "
        f"cells > 1%): {res['unreliable_months']['s1'] or 'none'}; "
        f"S2: {res['unreliable_months']['s2'] or 'none'}.",
        "",
    ]
    L += [
        "## Coverage by month",
        "",
        "| month | S1 acq/mo | S1 cell-days obs | S1 flood\\|obs | S2 acq/mo | "
        "S2 cell-days obs | S2 flood\\|obs |",
        "|---|---|---|---|---|---|---|",
    ]
    for a, b in zip(
        res["coverage_by_month"]["s1"], res["coverage_by_month"]["s2"], strict=True
    ):
        flag = "" if a["reliable"] else " (unreliable)"
        L.append(
            f"| {a['month']} | {a['acq_per_month']:.1f} | {a['cell_days_observed_frac']:.3f} | "
            f"{a['flood_rate_given_obs']:.3f}{flag} | {b['acq_per_month']:.1f} | "
            f"{b['cell_days_observed_frac']:.3f} | {b['flood_rate_given_obs']:.3f} |"
        )
    L += [
        "",
        "## P(observed | acquisition) vs 3-day CHIRPS rain",
        "",
        "| rain | S1 | S2 |",
        "|---|---|---|",
    ]
    for a, b in zip(
        res["p_observed_vs_rain"]["s1"], res["p_observed_vs_rain"]["s2"], strict=True
    ):
        L.append(f"| {a['rain3']} | {a['p_observed']:.3f} | {b['p_observed']:.3f} |")
    L += [
        "",
        "## Agreement on S1/S2 acquisitions within 1 day (both observed)",
        "",
        "| season | pairs | cells | IoU | S2 recall of S1 | S1 recall of S2 |",
        "|---|---|---|---|---|---|",
    ]
    for k, v in res["paired_agreement"].items():
        L.append(
            f"| {k} | {v['n_date_pairs']} | {v['both_observed_cells']} | {v['iou']:.3f} | "
            f"{v['s2_recall_of_s1']:.3f} | {v['s1_recall_of_s2']:.3f} |"
        )
    for w, rows in res["optical_miss_of_s1_floods"].items():
        L += [
            "",
            f"## What S2 records for S1-detected flood cell-days (S2 within {w})",
            "",
            "| stratum | S1 flood cell-days | S2 unobserved | S2 observed dry | S2 detected |",
            "|---|---|---|---|---|",
        ]
        for r in rows:
            L.append(
                f"| {r['stratum']} | {r['s1_flood_cell_days']} | {r['s2_unobserved']:.3f} | "
                f"{r['s2_observed_dry']:.3f} | {r['s2_detected']:.3f} |"
            )
    if "window7_wet_season" in res:
        w = res["window7_wet_season"]
        L += [
            "",
            f"## 7-day benchmark labels, flood season (months {res['wet_months']})",
            "",
            f"Of {w['s1_pos']} S1-positive (cell, window) labels, S2 labels "
            f"{w['frac_s2_positive']:.1%} positive, {w['frac_s2_negative']:.1%} negative "
            f"(clear but dry) and leaves {w['frac_s2_unobserved']:.1%} unobserved. A naive "
            f"pipeline (unobserved = dry) would turn {w['naive_s2_false_negative']:.1%} of "
            "S1 floods into negatives.",
        ]
    return "\n".join(L) + "\n"


def _figure(res: dict, path: Path) -> None:
    import matplotlib.pyplot as plt

    from afriflood.viz import GRID, INK_2, SERIES, apply_style

    apply_style()
    st = {
        "s1": dict(color=SERIES[0], marker="o", label="Sentinel-1 (radar)"),
        "s2": dict(color=SERIES[1], marker="s", label="Sentinel-2 (optical)"),
    }
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
    m = np.arange(1, 13)
    for s in SENSORS:
        cov = res["coverage_by_month"][s]
        ax[0].plot(m, [r["cell_days_observed_frac"] for r in cov], lw=2, ms=6, **st[s])
        fr = np.array([r["flood_rate_given_obs"] for r in cov])
        ok = np.array([r["reliable"] for r in cov])
        ax[1].plot(m, np.where(ok, fr, np.nan), lw=2, ms=6, **st[s])
        if (~ok).any():
            ax[1].plot(
                m[~ok],
                fr[~ok],
                ls="none",
                marker=st[s]["marker"],
                ms=6,
                mfc="white",
                mec=st[s]["color"],
                label="S1, flagged unreliable",
            )
    for a in ax[:2]:
        a.set_xticks(m, list(MONTHS))
    ax[0].set_title("Share of cell-days observed")
    ax[1].set_title("Flood rate when observed")
    ax[0].legend(frameon=False)
    ax[1].legend(frameon=False)
    rows = res["optical_miss_of_s1_floods"]["+-1d"]
    rows = [r for r in rows if r["stratum"] in RAIN_LABELS]
    x = np.arange(len(rows))
    parts = [
        ("s2_detected", "S2 detects", SERIES[2]),
        ("s2_observed_dry", "S2 sees it dry", SERIES[3]),
        ("s2_unobserved", "S2 unobserved (cloud)", GRID),
    ]
    bottom = np.zeros(len(rows))
    for key, lab, c in parts:
        v = np.array([r[key] for r in rows])
        ax[2].bar(
            x,
            v,
            bottom=bottom,
            color=c,
            label=lab,
            width=0.6,
            edgecolor="white",
            linewidth=1.5,
        )
        bottom += v
    ax[2].set_xticks(x, [r["stratum"] for r in rows])
    ax[2].set_xlabel("CHIRPS rain, previous 3 days", color=INK_2)
    ax[2].set_title("S2 label for S1-detected floods (±1 day)")
    ax[2].legend(
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=3,
        fontsize=8,
    )
    ax[2].set_ylim(0, 1)
    ax[2].set_ylabel("share of S1 flood cell-days", color=INK_2)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default="benoue")
    ap.add_argument("--raw", default="data/raw/ee")
    ap.add_argument("--forecast", default="none", choices=["none", "perfect"])
    ap.add_argument("--hand-max", type=float, default=15.0)
    args = ap.parse_args()

    raw = load_raw(Path(args.raw) / args.region)
    out = Path("data/processed")
    cubes = {}
    for s in SENSORS:
        c = build_real_cube(
            raw, sensor=s, forecast=args.forecast, hand_max=args.hand_max
        )
        path = out / f"{args.region}-real-{s}.npz"
        c.save(path)
        path.with_suffix(".json").write_text(json.dumps(c.meta, indent=2))
        cubes[s] = c
        print(
            f"{path}: {c.n_days} days {c.shape}, obs {c.obs_mask.mean():.4f}, "
            f"flood|obs {c.flood.sum() / max(c.obs_mask.sum(), 1):.4f}, "
            f"unreliable months {c.meta['unreliable_months']}",
            flush=True,
        )
    np.save(out / f"{args.region}-hand.npy", region_hand(raw))

    res = compare_sensors(raw, cubes=cubes, hand_max=args.hand_max)
    run = Path("runs") / f"real_{args.region}"
    run.mkdir(parents=True, exist_ok=True)
    (run / "label_bias.json").write_text(json.dumps(res, indent=2))
    (run / "label_bias.md").write_text(_markdown(res, args.region))
    _figure(res, run / "label_bias.png")
    print((run / "label_bias.md").read_text())


if __name__ == "__main__":
    main()
