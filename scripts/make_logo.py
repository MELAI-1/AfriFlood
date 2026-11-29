"""Generate the AfriFlood logo (SVG with outlined text + PNG renders).

The wordmark is converted to vector paths so the SVG renders identically on
GitHub, PyPI, and docs sites without requiring the font to be installed.

Usage::

    python scripts/make_logo.py            # writes into assets/
"""

from __future__ import annotations

import math
import subprocess
from pathlib import Path

from matplotlib.font_manager import FontProperties
from matplotlib.path import Path as MplPath
from matplotlib.textpath import TextPath

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"

# Brand palette ---------------------------------------------------------------
SUN = "#F0642B"  # warm sunset orange (Africa / risk)
WATER = "#1F7AE0"  # flood water blue
DEEP = "#0B3D91"  # deep water
INK_LIGHT = "#1B1F24"  # wordmark on light backgrounds
INK_DARK = "#F2F4F7"  # wordmark on dark backgrounds

FONT_FILE = "/usr/share/fonts/opentype/inter/InterDisplay-Medium.otf"


def text_to_svg_path(
    text: str, size: float, x0: float, baseline: float
) -> tuple[str, float]:
    """Return an SVG path ``d`` string for ``text`` and the rendered width."""
    prop = FontProperties(fname=FONT_FILE)
    tp = TextPath((0, 0), text, size=size, prop=prop)
    parts: list[str] = []
    verts, codes = tp.vertices, tp.codes
    i = 0

    def pt(v):  # flip y (font space is y-up)
        return f"{x0 + v[0]:.2f} {baseline - v[1]:.2f}"

    while i < len(codes):
        code = codes[i]
        if code == MplPath.MOVETO:
            parts.append(f"M{pt(verts[i])}")
            i += 1
        elif code == MplPath.LINETO:
            parts.append(f"L{pt(verts[i])}")
            i += 1
        elif code == MplPath.CURVE3:
            parts.append(f"Q{pt(verts[i])} {pt(verts[i + 1])}")
            i += 2
        elif code == MplPath.CURVE4:
            parts.append(f"C{pt(verts[i])} {pt(verts[i + 1])} {pt(verts[i + 2])}")
            i += 3
        elif code == MplPath.CLOSEPOLY:
            parts.append("Z")
            i += 1
        else:  # STOP
            i += 1
    width = tp.get_extents().x1
    return "".join(parts), width


def icon_group(cx: float, cy: float, r: float) -> str:
    """The AfriFlood mark: a rain drop whose body is filling with flood waves,
    with a sun dot rising off its shoulder (forecast + warning)."""
    # Teardrop: tip at top, round body below. Built from two cubic arcs.
    tip_y = cy - 1.55 * r
    d_drop = (
        f"M{cx:.2f} {tip_y:.2f}"
        f"C{cx + 0.35 * r:.2f} {cy - 1.0 * r:.2f} {cx + r:.2f} {cy - 0.45 * r:.2f} "
        f"{cx + r:.2f} {cy + 0.12 * r:.2f}"
        f"A{r:.2f} {r:.2f} 0 0 1 {cx - r:.2f} {cy + 0.12 * r:.2f}"
        f"C{cx - r:.2f} {cy - 0.45 * r:.2f} {cx - 0.35 * r:.2f} {cy - 1.0 * r:.2f} "
        f"{cx:.2f} {tip_y:.2f}Z"
    )
    stroke = 0.20 * r
    # Inner circle of the drop body (the arc above is centred at (cx, cy+0.12r)).
    ccy = cy + 0.12 * r
    r_in = r - stroke / 2 - 0.10 * r  # small gap between outline and water

    def chord_half_width(y: float) -> float:
        return math.sqrt(max(r_in**2 - (y - ccy) ** 2, 0.0))

    def wave_between(x_left: float, x_right: float, y: float, amp: float, humps: int):
        seg = (x_right - x_left) / humps
        d = ""
        for k in range(humps):
            sign = -1 if k % 2 == 0 else 1
            x1 = x_left + k * seg
            d += (
                f"C{x1 + seg / 3:.2f} {y + sign * amp:.2f} "
                f"{x1 + 2 * seg / 3:.2f} {y + sign * amp:.2f} "
                f"{x1 + seg:.2f} {y:.2f}"
            )
        return d

    # Filled flood water: wavy surface across a chord, closed along the bottom arc.
    water_y = ccy + 0.18 * r
    hw = chord_half_width(water_y)
    water = (
        f"M{cx - hw:.2f} {water_y:.2f}"
        + wave_between(cx - hw, cx + hw, water_y, 0.13 * r, 3)
        + f"A{r_in:.2f} {r_in:.2f} 0 0 1 {cx - hw:.2f} {water_y:.2f}Z"
    )
    # A second, rising wave line above the water (the forecast signal).
    line_y = ccy - 0.22 * r
    lw = chord_half_width(line_y) - 0.16 * r
    wave_line = f"M{cx - lw:.2f} {line_y:.2f}" + wave_between(
        cx - lw, cx + lw, line_y, 0.11 * r, 3
    )
    sun_r = 0.22 * r
    sun_cx = cx + 0.95 * r
    sun_cy = cy - 1.15 * r
    return f"""
  <path d="{water}" fill="{DEEP}"/>
  <path d="{wave_line}" fill="none" stroke="{WATER}" stroke-width="{0.10 * r:.2f}"
        stroke-linecap="round"/>
  <path d="{d_drop}" fill="none" stroke="{WATER}" stroke-width="{stroke:.2f}"
        stroke-linejoin="round"/>
  <circle cx="{sun_cx:.2f}" cy="{sun_cy:.2f}" r="{sun_r:.2f}" fill="{SUN}"/>"""


def build_svg(ink: str, with_wordmark: bool = True) -> str:
    r = 60.0
    pad = 30.0
    icon_w = 2 * r + 2 * pad
    height = 260.0
    cx, cy = pad + r, height / 2 + 0.25 * r
    body = icon_group(cx, cy, r)
    width = icon_w + pad
    if with_wordmark:
        size = 150.0
        baseline = height / 2 + 0.36 * size
        x0 = icon_w + 12
        d_afri, w_afri = text_to_svg_path("Afri", size, x0, baseline)
        d_flood, w_flood = text_to_svg_path("Flood", size, x0 + w_afri + 2, baseline)
        body += f'\n  <path d="{d_afri}" fill="{ink}"/>'
        body += f'\n  <path d="{d_flood}" fill="{WATER}"/>'
        width = x0 + w_afri + 2 + w_flood + pad
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" '
        f'width="{width:.0f}" height="{height:.0f}" role="img" aria-label="AfriFlood">'
        f"\n  <title>AfriFlood</title>{body}\n</svg>\n"
    )


def render_png(svg_path: Path, png_path: Path, width: int) -> None:
    subprocess.run(
        [
            "convert",
            "-background",
            "none",
            "-density",
            "300",
            str(svg_path),
            "-resize",
            f"{width}x",
            str(png_path),
        ],
        check=True,
    )


def main() -> None:
    ASSETS.mkdir(exist_ok=True)
    outputs = {
        "afriflood-logo.svg": build_svg(INK_LIGHT),
        "afriflood-logo-dark.svg": build_svg(INK_DARK),
        "afriflood-icon.svg": build_svg(INK_LIGHT, with_wordmark=False),
    }
    for name, svg in outputs.items():
        path = ASSETS / name
        path.write_text(svg)
        render_png(path, path.with_suffix(".png"), 1600 if "icon" not in name else 512)
        print("wrote", path, "and", path.with_suffix(".png").name)


if __name__ == "__main__":
    main()
