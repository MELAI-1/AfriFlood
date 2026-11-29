"""Build every paper figure as an editable Excalidraw scene from run outputs.

    python scripts/make_figures.py            # -> paper/figures/*.excalidraw

Numbers are read from:
- runs/real_<region>/label_bias.json (one per basin);
- runs/narval_report/metrics.csv.

Nothing is typed in by hand.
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
    sc.text(40, 10, "Clouds come with floods", size=34)
    first = len(sc.elements)
    # ground and river
    sc.line([(40, 380), (980, 380)], stroke=INK_2, stroke_width=2)
    sc.rect(470, 352, 420, 28, fill="#a5d8ff", stroke=SERIES[0], fill_style="hachure")
    sc.text(680, 392, "flooded floodplain", size=18, align="center", color=SERIES[0])
    # storm cloud and rain
    for cx, cy, r in [(560, 175, 55), (630, 150, 70), (710, 170, 58), (650, 200, 50)]:
        sc.ellipse(cx, cy, r, fill="#ced4da", stroke=INK_2, fill_style="solid")
    for i in range(7):
        x = 545 + i * 28
        sc.line([(x, 255), (x - 12, 300)], stroke=SERIES[0], stroke_width=2)
    sc.text(440, 262, "heavy rain", size=18, color=INK_2)

    # satellites
    def satellite(x, y, label, col):
        sc.rect(x - 14, y - 10, 28, 20, fill=col, stroke=INK, rounded=False)
        sc.rect(x - 52, y - 6, 34, 12, fill="#e9ecef", stroke=INK, rounded=False)
        sc.rect(x + 18, y - 6, 34, 12, fill="#e9ecef", stroke=INK, rounded=False)
        sc.text(x, y - 42, label, size=18, align="center", color=col)

    satellite(220, 70, "Sentinel-2 (optical)", COLORS["s2"])
    satellite(860, 70, "Sentinel-1 (radar)", COLORS["s1"])
    # optical view blocked by the cloud
    sc.arrow((240, 90), (500, 160), stroke=COLORS["s2"], stroke_style="dashed")
    sc.text(380, 190, "✗ blocked", size=20, align="center", color=COLORS["s2"])
    # radar view reaches the ground
    sc.arrow((850, 92), (760, 345), stroke=COLORS["s1"], stroke_width=3)
    sc.text(880, 230, "✓ sees\nthrough", size=20, align="left", color=COLORS["s1"])
    # consequences
    sc.rect(40, 430, 440, 92, stroke=COLORS["s2"])
    sc.text(
        60,
        442,
        "optical label: missing\n→ often recorded as 'no flood'",
        size=20,
        color=INK,
    )
    sc.rect(540, 430, 440, 92, stroke=COLORS["s1"])
    sc.text(560, 442, "radar label: flood", size=20, color=INK)
    if b:
        o2 = {r["rain3"]: r["p_observed"] for r in b["p_observed_vs_rain"]["s2"]}
        o1 = {r["rain3"]: r["p_observed"] for r in b["p_observed_vs_rain"]["s1"]}
        sc.text(
            60,
            540,
            f"Bénoué, after ≥20 mm of rain: Sentinel-2 sees {o2['>=20 mm']:.0%} of "
            f"cells it passes over, Sentinel-1 sees {o1['>=20 mm']:.0%}.",
            size=18,
            color=INK_2,
        )
    sc.shift(first, dy=60)
    return sc


# ----------------------------------------------------------------------------- fig 2
def fig_africa(bias: dict) -> Scene:
    """Dumbbell: P(Sentinel-2 sees the ground) after dry days vs heavy rain.

    Uses only Sentinel-2 and CHIRPS, so it is valid in every basin, including
    those where the radar reference fails its screen."""
    sc = Scene(seed=2)
    rows = [k for k in BASINS if k in bias]
    left, right, top, rh = 380, 900, 110, 46
    ax = Axis(0, 1, left, right)
    bottom = top + rh * len(rows)
    sc.text(
        40, 10, "Optical satellites lose sight of the ground when it rains", size=30
    )
    sc.text(
        40,
        52,
        "Share of Sentinel-2 acquisitions on which a cell is observed, "
        "by CHIRPS rain over the previous 3 days, 2015–2025",
        size=18,
        color=INK_2,
    )
    x_axis(
        sc,
        ax,
        bottom + 10,
        [0, 0.25, 0.5, 0.75, 1.0],
        label="cell observed by Sentinel-2",
        grid_to=top - 10,
    )
    for i, k in enumerate(rows):
        y = top + i * rh + rh / 2
        name, regime = BASINS[k]
        sc.text(left - 20, y - 12, name, size=16, align="right", font=2, color=INK)
        sc.text(right + 20, y - 10, regime, size=14, font=2, color=MUTED)
        o2 = {r["rain3"]: r["p_observed"] for r in bias[k]["p_observed_vs_rain"]["s2"]}
        dry, wet = o2["<1 mm"], o2[">=20 mm"]
        sc.line([(ax(dry), y), (ax(wet), y)], stroke=MUTED, stroke_width=2, roughness=0)
        marker(sc, ax(dry), y, SERIES[2], "circle")
        marker(sc, ax(wet), y, SERIES[1], "diamond")
    legend(
        sc,
        right + 160,
        top,
        [
            ("previous 3 days < 1 mm rain", SERIES[2], "circle"),
            ("previous 3 days ≥ 20 mm rain", SERIES[1], "diamond"),
        ],
    )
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
        ("afrifloodnet_naive", "AfriFlood-Net, naive labels"),
        ("afrifloodnet", "AfriFlood-Net"),
    ]
    protos = [
        ("temporal", "temporal", "circle", SERIES[0]),
        ("spatial_blocks", "spatial blocks", "square", SERIES[3]),
        ("lro_cameroon", "leave-region-out", "diamond", SERIES[1]),
    ]
    sc = Scene(seed=4)
    left, right, top, rh = 330, 860, 110, 52
    ax = Axis(0, 0.6, left, right)
    bottom = top + rh * len(methods)
    sc.text(40, 10, "AfriFlood-Synth: skill against the true floods", size=30)
    sc.text(
        40, 52, "PR-AUC at 3 days, oracle labels, mean of 3 seeds", size=18, color=INK_2
    )
    x_axis(
        sc,
        ax,
        bottom + 10,
        [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        fmt="{:.1f}",
        label="PR-AUC",
        grid_to=top - 10,
    )
    for i, (m, lab) in enumerate(methods):
        y = top + i * rh + rh / 2
        sc.text(
            left - 20,
            y - 12,
            lab,
            size=16,
            align="right",
            font=2,
            color=INK if m == "afrifloodnet" else INK_2,
        )
        for p, _, mk, col in protos:
            if (p, m) in mean:
                marker(sc, ax(mean[(p, m)]), y, col, mk)
    legend(sc, right + 30, top, [(lab, col, mk) for _, lab, mk, col in protos])
    return sc


def main() -> None:
    bias = load_bias()
    print("basins with label-bias results:", list(bias))
    figs = {
        "fig1_concept": fig_concept(bias),
        "fig2_africa_label_bias": fig_africa(bias) if bias else None,
        "fig3_pipeline": fig_pipeline(),
        "fig4_synthetic": fig_synthetic(),
    }
    for name, sc in figs.items():
        if sc is not None:
            print(sc.save(OUT / f"{name}.excalidraw"))


if __name__ == "__main__":
    main()
