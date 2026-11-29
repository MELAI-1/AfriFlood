"""AfriFlood visual identity for figures.

Categorical colours follow a CVD-validated palette in fixed order (slot -> method,
never cycled). Three slots sit below 3:1 contrast on white, so every figure pairs
colour with a distinct marker and a legend, and every number is also in a table.
"""

from __future__ import annotations

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

# Colour follows the method, never its rank in a given figure.
METHOD_STYLE: dict[str, dict[str, str]] = {
    "afrifloodnet": {
        "color": SERIES[0],
        "marker": "o",
        "label": "AfriFlood-Net (obs.-aware)",
    },
    "afrifloodnet_naive": {
        "color": SERIES[1],
        "marker": "s",
        "label": "AfriFlood-Net (naive labels)",
    },
    "gbdt": {"color": SERIES[2], "marker": "D", "label": "Gradient boosting"},
    "logistic": {"color": SERIES[3], "marker": "^", "label": "Logistic regression"},
    "persistence": {"color": SERIES[4], "marker": "v", "label": "Persistence"},
    "climatology": {"color": SERIES[5], "marker": "P", "label": "Climatology"},
}


def method_style(name: str) -> dict[str, str]:
    return METHOD_STYLE.get(name, {"color": MUTED, "marker": "x", "label": name})


def apply_style() -> None:
    import glob

    import matplotlib as mpl
    from matplotlib import font_manager

    for path in glob.glob(
        "/usr/share/fonts/**/Inter-*.otf", recursive=True
    ) + glob.glob("/usr/share/fonts/**/Inter*.ttf", recursive=True):
        try:
            font_manager.fontManager.addfont(path)
        except Exception:  # pragma: no cover - font registration is best effort
            pass
    import logging

    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    mpl.rcParams.update(
        {
            "font.family": ["Inter", "DejaVu Sans"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "semibold",
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.grid.axis": "y",
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelcolor": INK_2,
            "ytick.labelcolor": INK_2,
            "text.color": INK,
            "legend.fontsize": 8.5,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )
