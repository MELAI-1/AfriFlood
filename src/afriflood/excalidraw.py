"""Programmatic Excalidraw scenes for AfriFlood figures.

Every paper figure is an editable ``.excalidraw`` file: diagrams are composed
from shapes, and data figures place marks at exact data coordinates (the
hand-drawn look is in the stroke, never in the values). Open the files at
excalidraw.com to edit them, or export them with ``scripts/export_excalidraw.html``.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from afriflood.viz import INK, INK_2, MUTED, SERIES

HAND = 1  # Virgil, Excalidraw's hand-drawn font
NORMAL = 2  # Helvetica, for small numbers that must stay legible


@dataclass
class Scene:
    elements: list[dict] = field(default_factory=list)
    seed: int = 7

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    # -- primitives ----------------------------------------------------------
    def _base(self, kind: str, x: float, y: float, w: float, h: float, **kw) -> dict:
        el = {
            "id": f"{kind[:2]}{len(self.elements)}_{self._rng.randrange(10**8)}",
            "type": kind,
            "x": float(x),
            "y": float(y),
            "width": float(w),
            "height": float(h),
            "angle": 0,
            "strokeColor": kw.pop("stroke", INK),
            "backgroundColor": kw.pop("fill", "transparent"),
            "fillStyle": kw.pop("fill_style", "solid"),
            "strokeWidth": kw.pop("stroke_width", 2),
            "strokeStyle": kw.pop("stroke_style", "solid"),
            "roughness": kw.pop("roughness", 1),
            "opacity": kw.pop("opacity", 100),
            "groupIds": [],
            "frameId": None,
            "roundness": kw.pop("roundness", None),
            "seed": self._rng.randrange(1, 2**31),
            "version": 1,
            "versionNonce": self._rng.randrange(1, 2**31),
            "isDeleted": False,
            "boundElements": None,
            "updated": 1,
            "link": None,
            "locked": False,
        }
        el.update(kw)
        self.elements.append(el)
        return el

    def rect(self, x, y, w, h, rounded: bool = True, **kw) -> dict:
        return self._base(
            "rectangle", x, y, w, h, roundness={"type": 3} if rounded else None, **kw
        )

    def ellipse(self, cx, cy, r, **kw) -> dict:
        return self._base("ellipse", cx - r, cy - r, 2 * r, 2 * r, **kw)

    def diamond(self, cx, cy, r, **kw) -> dict:
        return self._base("diamond", cx - r, cy - r, 2 * r, 2 * r, **kw)

    def text(
        self,
        x,
        y,
        s: str,
        size: int = 20,
        align: str = "left",
        font: int = HAND,
        color: str = INK,
        **kw,
    ) -> dict:
        lines = s.split("\n")
        w = max(len(line) for line in lines) * size * 0.55
        h = len(lines) * size * 1.25
        x0 = {"left": x, "center": x - w / 2, "right": x - w}[align]
        return self._base(
            "text",
            x0,
            y,
            w,
            h,
            stroke=color,
            text=s,
            originalText=s,
            fontSize=size,
            fontFamily=font,
            textAlign=align,
            verticalAlign="top",
            containerId=None,
            lineHeight=1.25,
            autoResize=True,
            **kw,
        )

    def line(self, pts: list[tuple[float, float]], arrow: bool = False, **kw) -> dict:
        x0, y0 = pts[0]
        rel = [[float(px - x0), float(py - y0)] for px, py in pts]
        xs, ys = [p[0] for p in rel], [p[1] for p in rel]
        return self._base(
            "arrow" if arrow else "line",
            x0,
            y0,
            max(xs) - min(xs),
            max(ys) - min(ys),
            points=rel,
            lastCommittedPoint=None,
            startBinding=None,
            endBinding=None,
            startArrowhead=None,
            endArrowhead="arrow" if arrow else None,
            **kw,
        )

    def arrow(self, a, b, **kw) -> dict:
        return self.line([a, b], arrow=True, **kw)

    def shift(self, start: int, dx: float = 0, dy: float = 0) -> None:
        """Move every element added from index ``start`` on (layout helper)."""
        for el in self.elements[start:]:
            el["x"] += dx
            el["y"] += dy

    # -- output ----------------------------------------------------------------
    def to_dict(self) -> dict:
        return {
            "type": "excalidraw",
            "version": 2,
            "source": "https://github.com/MELAI-1/AfriFlood",
            "elements": self.elements,
            "appState": {"viewBackgroundColor": "#ffffff", "gridSize": None},
            "files": {},
        }

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=1))
        return path


# ----------------------------------------------------------------------------- charts
@dataclass
class Axis:
    """Linear map from data to canvas on one axis."""

    lo: float
    hi: float
    a: float  # canvas start
    b: float  # canvas end

    def __call__(self, v: float) -> float:
        return self.a + (v - self.lo) / (self.hi - self.lo) * (self.b - self.a)


def x_axis(
    sc: Scene,
    ax: Axis,
    y: float,
    ticks,
    fmt="{:.0%}",
    label: str = "",
    grid_to: float | None = None,
    size: int = 14,
) -> None:
    """Horizontal axis with ticks; optional light vertical grid up to ``grid_to``.

    ``size`` is the tick-label font size; the axis label is 4 px larger."""
    sc.line([(ax.a, y), (ax.b, y)], stroke=MUTED, stroke_width=1, roughness=0)
    for t in ticks:
        x = ax(t)
        if grid_to is not None:
            sc.line(
                [(x, grid_to), (x, y)],
                stroke="#e1e0d9",
                stroke_width=1,
                roughness=0,
                stroke_style="dashed",
            )
        sc.text(
            x, y + 8, fmt.format(t), size=size, align="center", font=NORMAL, color=INK_2
        )
    if label:
        sc.text(
            (ax.a + ax.b) / 2,
            y + 2.3 * size,
            label,
            size=size + 4,
            align="center",
            color=INK_2,
        )


def legend(
    sc: Scene,
    x: float,
    y: float,
    items: list[tuple[str, str, str]],
    size: int = 16,
    row: bool = False,
    gap: float = 28,
) -> None:
    """``items`` = (label, colour, marker) with marker in {circle, diamond, square}.

    Stacked by default; ``row=True`` lays the entries out left to right."""
    cx = x
    for i, (lab, col, mk) in enumerate(items):
        cy = y if row else y + i * size * 1.75
        marker(sc, cx + 8, cy + size * 0.62, col, mk, r=size * 0.42)
        t = sc.text(cx + 24, cy, lab, size=size, color=INK_2)
        if row:
            cx += 24 + t["width"] + gap


def marker(
    sc: Scene, cx: float, cy: float, color: str, kind: str = "circle", r: float = 7
) -> None:
    kw = dict(stroke=color, fill=color, fill_style="solid", roughness=0, stroke_width=1)
    if kind == "circle":
        sc.ellipse(cx, cy, r, **kw)
    elif kind == "diamond":
        sc.diamond(cx, cy, r + 1, **kw)
    else:
        sc.rect(cx - r, cy - r, 2 * r, 2 * r, rounded=False, **kw)


COLORS = {"s1": SERIES[0], "s2": SERIES[1], "good": SERIES[2], "warn": SERIES[3]}
