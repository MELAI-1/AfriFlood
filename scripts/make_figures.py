"""Build every paper figure as an editable Excalidraw scene from run outputs.

    python scripts/make_figures.py            # -> paper/figures/*.excalidraw

Numbers are read from:
- runs/real_<region>/label_bias.json (one per basin);
- runs/narval_report/metrics.csv;
- docs/results_blind_2026.json (the frozen blind test).

Nothing is typed in by hand. Scenes are sized for one column of a two-column
paper (about 640 px wide, text 17-21 px, so 6.5-8 pt once printed) and carry
no title: the LaTeX caption is the title.
"""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

from afriflood.excalidraw import COLORS, Axis, Scene, legend, marker, x_axis
from afriflood.viz import INK, INK_2, MUTED, SERIES

OUT = Path("paper/figures")

# Display order and regime of each basin (north to south, grouped by regime).
BASINS = {
    "inner_niger_delta": ("Inner Niger Delta, Mali", "Sahelian"),
    "niger_niamey": ("Niger at Niamey, Niger", "Sahelian"),
    "logone": ("Logone floodplain, Cameroon–Chad", "Sudanian"),
    "benoue": ("Bénoué at Garoua, Cameroon", "Sudanian"),
    "sudd": ("Sudd wetland, South Sudan", "Nilotic"),
    "shabelle": ("Shabelle at Beledweyne, Somalia", "East African"),
    "ubangi": ("Ubangi at Impfondo, Congo", "Equatorial"),
    "tana": ("Lower Tana, Kenya", "East African"),
    "shire": ("Lower Shire, Malawi–Mozambique", "Southern African"),
    "okavango": ("Okavango Delta, Botswana", "Southern African"),
}


SHORT = {
    "inner_niger_delta": "Inner Niger Delta",
    "niger_niamey": "Niger at Niamey",
    "logone": "Logone floodplain",
    "benoue": "Bénoué",
    "sudd": "Sudd",
    "shabelle": "Shabelle",
    "ubangi": "Ubangi",
    "tana": "Lower Tana",
    "shire": "Lower Shire",
    "okavango": "Okavango Delta",
}
W = 640  # column-width canvas
FS = 19  # label font size


def load_bias() -> dict[str, dict]:
    out = {}
    for key in BASINS:
        p = Path("runs") / f"real_{key}" / "label_bias.json"
        if p.exists():
            out[key] = json.loads(p.read_text())
    return out


def miss(res: dict, stratum: str, window: str = "+-1d") -> dict:
    return next(
        r for r in res["optical_miss_of_s1_floods"][window] if r["stratum"] == stratum
    )


# ----------------------------------------------------------------------------- fig 1
def fig_concept(bias: dict) -> Scene:
    """Clouds come with floods: why optical labels go missing when they matter."""
    b = bias.get("benoue")
    sc = Scene(seed=1)
    # ground and floodplain
    sc.line([(20, 300), (620, 300)], stroke=INK_2, stroke_width=2)
    sc.rect(250, 278, 300, 22, fill="#a5d8ff", stroke=SERIES[0], fill_style="hachure")
    sc.text(400, 308, "flooded floodplain", size=FS, align="center", color=SERIES[0])
    # storm cloud and rain
    for cx, cy, r in [(290, 150, 40), (345, 130, 52), (405, 148, 42), (350, 172, 38)]:
        sc.ellipse(cx, cy, r, fill="#ced4da", stroke=INK_2, fill_style="solid")
    for i in range(6):
        x = 285 + i * 24
        sc.line([(x, 215), (x - 10, 252)], stroke=SERIES[0], stroke_width=2)
    sc.text(150, 222, "heavy rain", size=FS, color=INK_2)

    def satellite(x, y, label, col, align):
        sc.rect(x - 12, y - 9, 24, 18, fill=col, stroke=INK, rounded=False)
        sc.rect(x - 44, y - 5, 28, 10, fill="#e9ecef", stroke=INK, rounded=False)
        sc.rect(x + 16, y - 5, 28, 10, fill="#e9ecef", stroke=INK, rounded=False)
        lx = {"left": x - 44, "right": x + 44}[align]
        sc.text(lx, y - 40, label, size=FS + 1, align=align, color=col)

    satellite(70, 60, "Sentinel-2 (optical)", COLORS["s2"], "left")
    satellite(570, 60, "Sentinel-1 (radar)", COLORS["s1"], "right")
    sc.arrow((90, 76), (262, 132), stroke=COLORS["s2"], stroke_style="dashed")
    sc.text(60, 120, "✗ blocked", size=FS + 1, color=COLORS["s2"])
    sc.arrow((560, 78), (470, 272), stroke=COLORS["s1"], stroke_width=3)
    sc.text(530, 150, "✓ sees\nthrough", size=FS + 1, color=COLORS["s1"])
    # consequences
    sc.rect(20, 350, 300, 74, stroke=COLORS["s2"])
    sc.text(34, 360, "optical label: missing\n→ often stored as 'no flood'", size=FS)
    sc.rect(340, 350, 280, 74, stroke=COLORS["s1"])
    sc.text(354, 360, "radar label: flood", size=FS)
    if b:
        o2 = {r["rain3"]: r["p_observed"] for r in b["p_observed_vs_rain"]["s2"]}
        o1 = {r["rain3"]: r["p_observed"] for r in b["p_observed_vs_rain"]["s1"]}
        sc.text(
            20,
            440,
            f"Bénoué, after ≥20 mm of rain: Sentinel-2 sees {o2['>=20 mm']:.0%}\n"
            f"of the cells it passes over, Sentinel-1 sees {o1['>=20 mm']:.0%}.",
            size=FS - 1,
            color=INK_2,
        )
    return sc


# ----------------------------------------------------------------------------- fig 2
def fig_africa(bias: dict) -> Scene:
    """Dumbbell: P(Sentinel-2 sees the ground) after dry days vs heavy rain.

    Uses only Sentinel-2 and CHIRPS, so it is valid in every basin, including
    those where the radar reference fails its screen."""
    sc = Scene(seed=2)
    rows = [k for k in BASINS if k in bias]
    left, right, top, rh = 215, 615, 60, 36
    ax = Axis(0, 1, left, right)
    bottom = top + rh * len(rows)
    legend(
        sc,
        20,
        0,
        [
            ("previous 3 days < 1 mm", SERIES[2], "circle"),
            ("≥ 20 mm of rain", SERIES[1], "diamond"),
        ],
        size=FS - 1,
        row=True,
    )
    x_axis(
        sc,
        ax,
        bottom + 6,
        [0, 0.25, 0.5, 0.75, 1.0],
        label="cell observed by Sentinel-2",
        grid_to=top - 10,
        size=17,
    )
    for i, k in enumerate(rows):
        y = top + i * rh + rh / 2
        sc.text(left - 14, y - 12, SHORT[k], size=FS, align="right", font=2)
        o2 = {r["rain3"]: r["p_observed"] for r in bias[k]["p_observed_vs_rain"]["s2"]}
        dry, wet = o2["<1 mm"], o2[">=20 mm"]
        sc.line([(ax(dry), y), (ax(wet), y)], stroke=MUTED, stroke_width=2, roughness=0)
        marker(sc, ax(dry), y, SERIES[2], "circle", r=8)
        marker(sc, ax(wet), y, SERIES[1], "diamond", r=8)
    return sc


# ----------------------------------------------------------------------------- fig 5
def fig_blind(path: Path = Path("docs/results_blind_2026.json")) -> Scene | None:
    """Blind test 2026: PR-AUC of the frozen model (95% CI) vs the two references."""
    if not path.exists():
        return None
    res = json.loads(path.read_text())
    names = {"benoue": "Bénoué", "ubangi": "Ubangi", "shire": "Lower Shire"}
    sc = Scene(seed=5)
    left, right, top, rh, gap = 200, 615, 62, 32, 16
    ax = Axis(0.5, 1.0, left, right)
    col = {"model": SERIES[0], "clim": SERIES[1], "pers": SERIES[2]}
    legend(
        sc,
        20,
        0,
        [
            ("AfriFlood-Net, 95% CI", col["model"], "circle"),
            ("climatology", col["clim"], "square"),
            ("persistence", col["pers"], "diamond"),
        ],
        size=FS - 1,
        row=True,
        gap=22,
    )
    y = top
    ys = []
    for b, name in names.items():
        if b not in res:
            continue
        sc.text(20, y + rh / 2 - 12, name, size=FS, font=2)
        for h in ("1d", "3d", "7d"):
            cy = y + rh / 2
            s = res[b]["horizons"][h]["scores"]
            m, lo, hi = s["model"]["pr_auc"], *s["model"]["pr_auc_ci"]
            c, p = s["climatology"]["pr_auc"], s["persistence"]["pr_auc"]
            sc.text(
                left - 14,
                cy - 12,
                h.replace("d", " d"),
                size=FS,
                align="right",
                font=2,
                color=INK_2,
            )
            sc.line(
                [(ax(max(c, p)), cy), (ax(m), cy)],
                stroke=MUTED,
                stroke_width=2,
                roughness=0,
            )
            marker(sc, ax(c), cy, col["clim"], "square", r=7)
            marker(sc, ax(p), cy, col["pers"], "diamond", r=8)
            sc.line(
                [(ax(lo), cy), (ax(hi), cy)],
                stroke=col["model"],
                stroke_width=3,
                roughness=0,
            )
            for e in (lo, hi):
                sc.line(
                    [(ax(e), cy - 6), (ax(e), cy + 6)],
                    stroke=col["model"],
                    stroke_width=2,
                    roughness=0,
                )
            marker(sc, ax(m), cy, col["model"], "circle", r=8)
            ys.append(cy)
            y += rh
        y += gap
    x_axis(
        sc,
        ax,
        y - gap + 6,
        [0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
        fmt="{:.1f}",
        label="PR-AUC, 1 Jan to 30 Nov 2026",
        grid_to=top - 10,
        size=17,
    )
    # keep grid lines behind the marks
    grid = [e for e in sc.elements if e.get("strokeStyle") == "dashed"]
    sc.elements = grid + [e for e in sc.elements if e not in grid]
    return sc


# ----------------------------------------------------------------------------- fig 3
def fig_pipeline() -> Scene:
    sc = Scene(seed=3)
    sc.text(40, 10, "AfriFlood: three states kept apart", size=30)
    boxes = [
        (
            40,
            90,
            "Earth Engine\nCHIRPS rain · S1 radar · S2 optical\nDEM · HydroSHEDS · GSW",
        ),
        (
            40,
            260,
            "AfriFlood-Synth\nrouted hydrology, MNAR clouds,\nknown latent floods",
        ),
        (
            420,
            160,
            "FloodCube\nflood (latent)  ·  obs_mask (sensor)\nrain_mask (input)  ·  drainage graph",
        ),
        (
            820,
            90,
            "Models\nlogistic · GBDT\nAfriFlood-Net (gated, routed,\nhazard head)",
        ),
        (
            820,
            260,
            "Evaluation\nobserved vs oracle labels\ntemporal · spatial · leave-region-out",
        ),
    ]
    for x, y, t in boxes:
        sc.rect(x, y, 330, 120, stroke=INK)
        sc.text(x + 165, y + 14, t, size=17, align="center")
    sc.arrow((370, 150), (420, 210), stroke=INK_2)
    sc.arrow((370, 320), (420, 250), stroke=INK_2)
    sc.arrow((750, 205), (820, 150), stroke=INK_2)
    sc.arrow((750, 235), (820, 310), stroke=INK_2)
    sc.text(585, 300, "unobserved ≠ dry", size=20, align="center", color=COLORS["s2"])
    return sc


# ----------------------------------------------------------------------------- fig 4
def fig_synthetic(path: Path = Path("runs/narval_report/metrics.csv")) -> Scene | None:
    if not path.exists():
        return None
    acc: dict = defaultdict(list)
    with path.open() as f:
        for r in csv.DictReader(f):
            if (
                r["scenario"] == "nominal"
                and r["horizon"] == "3"
                and r["target"] == "oracle"
            ):
                acc[(r["protocol"], r["method"])].append(float(r["pr_auc"]))
    mean = {k: sum(v) / len(v) for k, v in acc.items()}
    methods = [
        ("persistence", "Persistence"),
        ("gbdt", "Gradient boosting"),
        ("logistic", "Logistic regression"),
        ("afrifloodnet_naive", "AfriFlood-Net (naive)"),
        ("afrifloodnet", "AfriFlood-Net"),
    ]
    protos = [
        ("temporal", "temporal", "circle", SERIES[0]),
        ("spatial_blocks", "spatial blocks", "square", SERIES[3]),
        ("lro_cameroon", "leave-region-out", "diamond", SERIES[1]),
    ]
    sc = Scene(seed=4)
    left, right, top, rh = 245, 615, 60, 38
    ax = Axis(0, 0.6, left, right)
    bottom = top + rh * len(methods)
    legend(
        sc,
        20,
        0,
        [(lab, col, mk) for _, lab, mk, col in protos],
        size=FS - 1,
        row=True,
        gap=22,
    )
    x_axis(
        sc,
        ax,
        bottom + 6,
        [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        fmt="{:.1f}",
        label="PR-AUC at 3 days, true floods",
        grid_to=top - 10,
        size=17,
    )
    for i, (m, lab) in enumerate(methods):
        y = top + i * rh + rh / 2
        sc.text(
            left - 14,
            y - 12,
            lab,
            size=FS,
            align="right",
            font=2,
            color=INK if m == "afrifloodnet" else INK_2,
        )
        for p, _, mk, col in protos:
            if (p, m) in mean:
                marker(sc, ax(mean[(p, m)]), y, col, mk, r=8)
    return sc


def main() -> None:
    bias = load_bias()
    print("basins with label-bias results:", list(bias))
    figs = {
        "fig1_concept": fig_concept(bias),
        "fig2_africa_label_bias": fig_africa(bias) if bias else None,
        "fig3_pipeline": fig_pipeline(),
        "fig4_synthetic": fig_synthetic(),
        "fig5_blind_2026": fig_blind(),
    }
    for name, sc in figs.items():
        if sc is not None:
            print(sc.save(OUT / f"{name}.excalidraw"))


if __name__ == "__main__":
    main()
