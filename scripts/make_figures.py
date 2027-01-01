"""Build every paper figure as a vector PDF from run outputs.

    python scripts/make_figures.py            # -> paper/figures/*.pdf

Numbers are read from:
- runs/real_<region>/label_bias.json (one per basin);
- runs/narval_report/metrics.csv;
- docs/results_blind_2026*.json (the frozen blind tests), when they exist.

Nothing is typed in by hand.

Style:
- Every figure is 3.3 in wide, one ACM/KDD column, and is included at its
  natural size, so text prints at 7.5-8 pt.
- One sans-serif font (Arial; Helvetica in the TikZ diagram) and fonts embedded
  in the PDF.
- Okabe-Ito colours, and every series also differs by marker or line style.
- No title inside a figure: the LaTeX caption is the title.
- The mechanism diagram (fig 1) is TikZ, written by this script with its
  numbers from the data and compiled with pdflatex.
"""

from __future__ import annotations

import csv
import json
import subprocess
from collections import defaultdict
from pathlib import Path

import matplotlib as mpl

mpl.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

OUT = Path("paper/figures")
COL = 3.3  # inches, one column of acmart sigconf (241 pt)

BLUE, ORANGE, GREEN, VERM, PURPLE, SKY, BLACK = (
    "#0072B2",
    "#E69F00",
    "#009E73",
    "#D55E00",
    "#CC79A7",
    "#56B4E9",
    "#000000",
)
GREY = "#8c8c8c"

mpl.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Nimbus Sans", "DejaVu Sans"],
        "font.size": 8,
        "axes.labelsize": 8,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "legend.handletextpad": 0.3,
        "legend.columnspacing": 1.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 0,
        "axes.grid": True,
        "axes.grid.axis": "x",
        "grid.alpha": 0.2,
        "grid.linewidth": 0.5,
        "grid.color": BLACK,
        "axes.axisbelow": True,
        "lines.linewidth": 1.0,
        "lines.markersize": 4.5,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

# Display order and regime of each basin (north to south, grouped by regime).
BASINS = {
    "inner_niger_delta": ("Inner Niger Delta", "Sahelian"),
    "niger_niamey": ("Niger at Niamey", "Sahelian"),
    "logone": ("Logone floodplain", "Sudanian"),
    "benoue": ("Bénoué", "Sudanian"),
    "sudd": ("Sudd", "Nilotic"),
    "shabelle": ("Shabelle", "East African"),
    "ubangi": ("Ubangi", "Equatorial"),
    "tana": ("Lower Tana", "East African"),
    "shire": ("Lower Shire", "Southern African"),
    "okavango": ("Okavango Delta", "Southern African"),
    "niger_lokoja": ("Niger at Lokoja", "Guinean"),
    "oti": ("Oti River", "Sudanian"),
    "pungwe_buzi": ("Pungwe–Buzi", "Southern African"),
    "lower_limpopo": ("Lower Limpopo", "Southern African"),
}


def save(fig, name: str) -> Path:
    """Save at exactly COL inches wide (no tight bbox, which would change it)."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.pdf"
    fig.savefig(path)
    plt.close(fig)
    return path


def top_legend(fig, handles, labels) -> None:
    """One row of legend entries, centred above the plot."""
    fig.legend(
        handles,
        labels,
        ncol=len(labels),
        loc="upper center",
        bbox_to_anchor=(0.5, 1.0),
        borderaxespad=0.1,
        columnspacing=0.9,
    )


def load_bias() -> dict[str, dict]:
    out = {}
    for key in BASINS:
        p = Path("runs") / f"real_{key}" / "label_bias.json"
        if p.exists():
            out[key] = json.loads(p.read_text())
    return out


def p_seen(res: dict, sensor: str) -> dict[str, float]:
    return {r["rain3"]: r["p_observed"] for r in res["p_observed_vs_rain"][sensor]}


# ----------------------------------------------------------------------------- fig 1
TIKZ = r"""\documentclass[tikz,border=1pt]{standalone}
\usepackage[scaled]{helvet}\renewcommand{\familydefault}{\sfdefault}
\usepackage[T1]{fontenc}\usepackage[utf8]{inputenc}
\usetikzlibrary{arrows.meta,calc,patterns}
\definecolor{okblue}{HTML}{0072B2}\definecolor{okverm}{HTML}{D55E00}
\begin{document}
\begin{tikzpicture}[x=1.0cm,y=0.92cm,font=\footnotesize,
  arr/.style={-{Latex[length=1.8mm]},line width=0.8pt},
  lab/.style={draw=black!70,line width=0.5pt,rounded corners=1.5pt,align=center,
              inner sep=3pt,text width=3.6cm,minimum height=1.0cm}]
% ground and floodplain
\draw[black!70,line width=0.6pt] (0,0) -- (8.2,0);
\fill[okblue!18] (2.9,0) rectangle (5.9,0.28);
\draw[okblue,line width=0.5pt] (2.9,0.28) -- (5.9,0.28);
\node[okblue,anchor=north] at (4.4,-0.04) {flooded floodplain};
% storm cloud and rain
\foreach \x/\y/\r in {3.5/2.3/0.42, 4.1/2.55/0.55, 4.75/2.3/0.45, 4.1/2.05/0.42}
  \fill[black!18] (\x,\y) circle (\r);
\foreach \x in {3.45,3.75,...,4.95}
  \draw[okblue!80,line width=0.6pt] (\x,1.55) -- ++(-0.12,-0.6);
\node[anchor=east,black!75] at (3.2,1.25) {heavy rain};
% satellites
\newcommand{\sat}[3]{%
  \fill[#3] (#1-0.16,#2-0.12) rectangle (#1+0.16,#2+0.12);
  \draw[black!70,line width=0.4pt,fill=black!8] (#1-0.58,#2-0.06) rectangle (#1-0.2,#2+0.06);
  \draw[black!70,line width=0.4pt,fill=black!8] (#1+0.2,#2-0.06) rectangle (#1+0.58,#2+0.06);}
\sat{0.75}{3.55}{okverm}
\sat{7.45}{3.55}{okblue}
\node[okverm,anchor=south west,inner xsep=0pt] at (0.17,3.72) {Sentinel-2 (optical)};
\node[okblue,anchor=south east,inner xsep=0pt] at (8.03,3.72) {Sentinel-1 (radar)};
% optical ray stops at the cloud, radar ray reaches the ground
\draw[arr,okverm,dashed] (0.95,3.35) -- (3.05,2.45);
\draw[okverm,line width=0.9pt] (2.95,2.25) -- ++(0.22,0.22) (2.95,2.47) -- ++(0.22,-0.22);
\node[okverm,anchor=north east] at (2.2,2.75) {blocked};
\draw[arr,okblue] (7.25,3.35) -- (5.2,0.33);
\node[okblue,anchor=west,align=left] at (6.5,1.75) {sees\\through};
% what each label records
\node[lab,draw=okverm,anchor=north west,inner xsep=2pt] at (0,-0.6)
  {optical label: missing,\\often stored as ``no flood''\\[1pt]
   {\scriptsize Bénoué, heavy rain: sees @S2@}};
\node[lab,draw=okblue,anchor=north east,inner xsep=2pt] at (8.2,-0.6)
  {radar label: flood\\[1pt]
   {\scriptsize Bénoué, heavy rain: sees @S1@}};
\end{tikzpicture}
\end{document}
"""


def fig_concept(bias: dict) -> Path | None:
    b = bias.get("benoue")
    if not b:
        return None
    pct = {s: f"{100 * p_seen(b, s)['>=20 mm']:.0f}\\%" for s in ("s1", "s2")}
    src = OUT / "src"
    src.mkdir(parents=True, exist_ok=True)
    tex = src / "fig1_concept.tex"
    tex.write_text(TIKZ.replace("@S2@", pct["s2"]).replace("@S1@", pct["s1"]))
    subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", tex.name],
        cwd=src,
        check=True,
        capture_output=True,
    )
    out = OUT / "fig1_concept.pdf"
    (src / "fig1_concept.pdf").replace(out)
    for ext in ("aux", "log"):
        (src / f"fig1_concept.{ext}").unlink(missing_ok=True)
    return out


# ----------------------------------------------------------------------------- fig 2
def fig_africa(bias: dict) -> Path | None:
    """Dumbbell: P(Sentinel-2 sees the ground) after dry days vs heavy rain.

    Uses only Sentinel-2 and CHIRPS, so it is valid in every basin, including
    those where the radar reference fails its screen."""
    rows = [k for k in BASINS if k in bias]
    if not rows:
        return None
    fig, ax = plt.subplots(figsize=(COL, 0.32 + 0.205 * len(rows) + 0.55))
    for i, k in enumerate(rows):
        o = p_seen(bias[k], "s2")
        dry, wet = o["<1 mm"], o[">=20 mm"]
        ax.plot([wet, dry], [i, i], color=GREY, lw=1.2, zorder=1)
        ax.plot(dry, i, "o", color=BLUE, zorder=3, label="previous 3 days < 1 mm")
        ax.plot(wet, i, "D", color=VERM, ms=4, zorder=3, label="≥ 20 mm of rain")
    ax.set_yticks(range(len(rows)), [BASINS[k][0] for k in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "25%", "50%", "75%", "100%"])
    ax.set_xlabel("Passes on which Sentinel-2 sees the cell")
    ax.spines["left"].set_visible(False)
    h, lab = ax.get_legend_handles_labels()
    top_legend(fig, h[:2], lab[:2])
    fig.subplots_adjust(left=0.30, right=0.94, top=1 - 0.30 / fig.get_figheight())
    fig.subplots_adjust(bottom=0.45 / fig.get_figheight())
    return save(fig, "fig2_africa_label_bias")


# ----------------------------------------------------------------------------- fig 4
def fig_synthetic(path: Path = Path("runs/narval_report/metrics.csv")) -> Path | None:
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
        ("temporal", "temporal", "o", BLUE),
        ("spatial_blocks", "spatial blocks", "s", ORANGE),
        ("lro_cameroon", "leave-region-out", "D", GREEN),
    ]
    fig, ax = plt.subplots(figsize=(COL, 1.75))
    for j, (p, lab, mk, col) in enumerate(protos):
        xs, ys = [], []
        for i, (m, _) in enumerate(methods):
            if (p, m) in mean:
                xs.append(mean[(p, m)])
                ys.append(i + (j - 1) * 0.18)
        ax.plot(xs, ys, mk, color=col, label=lab, ms=4 if mk == "D" else 4.5)
    ax.set_yticks(range(len(methods)), [lab for _, lab in methods])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.6)
    ax.set_xlabel("PR-AUC at 3 days against the true floods")
    ax.spines["left"].set_visible(False)
    top_legend(fig, *ax.get_legend_handles_labels())
    fig.subplots_adjust(left=0.36, right=0.95, top=0.86, bottom=0.25)
    return save(fig, "fig4_synthetic")


# ----------------------------------------------------------------------------- fig 5
BLIND_FILES = (
    "results_blind_2026.json",
    "results_blind_2026_ext.json",
    "results_blind_2026_ems.json",
)
# Radar tier of each blind-tested basin (docs/africa_label_bias.md).
BLIND_GROUPS = (
    (
        "Corroborated by Sentinel-2",
        ("benoue", "ubangi", "shire", "niger_lokoja", "oti", "lower_limpopo"),
    ),
    ("Screened only", ("logone", "sudd", "shabelle", "okavango")),
)


def load_blind() -> dict:
    res: dict = {}
    for name in BLIND_FILES:
        p = Path("docs") / name
        if p.exists():
            # later files re-run earlier basins with more models: they win
            res.update(json.loads(p.read_text()))
    return res


def fig_blind(lead: str = "3d") -> Path | None:
    """Blind test 2026 at one lead: PR-AUC of the frozen network (95% CI), the
    frozen gradient-boosting model and the two references, one row per basin."""
    res = load_blind()
    groups = [(t, [b for b in bs if b in res]) for t, bs in BLIND_GROUPS]
    groups = [(t, bs) for t, bs in groups if bs]
    if not groups:
        return None
    rows = sum(len(bs) for _, bs in groups) + 1.2 * len(groups)
    fig, ax = plt.subplots(figsize=(COL, 0.62 + 0.19 * rows + 0.4))
    y, ticks, labels, heads = 0.0, [], [], []
    for title, bs in groups:
        heads.append((y, title))
        y += 1.0
        for b in bs:
            s = res[b]["horizons"][lead]["scores"]
            m, (lo, hi) = s["model"]["pr_auc"], s["model"]["pr_auc_ci"]
            c, p = s["climatology"]["pr_auc"], s["persistence"]["pr_auc"]
            ax.plot([max(c, p), m], [y, y], color=GREY, lw=1.2, zorder=1)
            ax.plot(c, y, "s", color=ORANGE, ms=4, zorder=2, label="climatology")
            ax.plot(p, y, "D", color=GREEN, ms=3.6, zorder=2, label="persistence")
            g = res[b].get("net_vs_gbdt", {}).get(lead)
            if g:
                ax.plot(
                    g["gbdt"]["pr_auc"],
                    y,
                    "^",
                    mfc="white",
                    mec=PURPLE,
                    mew=1.0,
                    ms=4.2,
                    zorder=4,
                    label="gradient boosting",
                )
            ax.errorbar(
                m,
                y,
                xerr=[[m - lo], [hi - m]],
                fmt="o",
                color=BLUE,
                ms=4.5,
                elinewidth=1.0,
                capsize=1.8,
                capthick=0.8,
                zorder=3,
                label="AfriFlood-Net, 95% CI",
            )
            ticks.append(y)
            labels.append(BASINS[b][0])
            y += 1
        y += 0.2
    ax.set_yticks(ticks, labels)
    ax.set_ylim(y - 0.2, -0.8)
    ax.set_xlim(0.15, 1.0)
    ax.set_xlabel(f"PR-AUC at {lead.replace('d', ' days')}, blind year 2026")
    ax.spines["left"].set_visible(False)
    for yh, title in heads:
        ax.text(
            0.02,
            yh,
            title,
            transform=blended_transform_factory(fig.transFigure, ax.transData),
            ha="left",
            va="center",
            fontsize=7.5,
            style="italic",
        )
    h, lab = ax.get_legend_handles_labels()
    keep = {}
    for hh, ll in zip(h, lab, strict=True):
        keep.setdefault(ll, hh)
    names = [
        k
        for k in (
            "AfriFlood-Net, 95% CI",
            "gradient boosting",
            "climatology",
            "persistence",
        )
        if k in keep
    ]
    fig.legend(
        [keep[k] for k in names],
        names,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.6, 1.0),
        borderaxespad=0.1,
        columnspacing=0.9,
    )
    H = fig.get_figheight()
    fig.subplots_adjust(left=0.36, right=0.96, top=1 - 0.42 / H, bottom=0.4 / H)
    return save(fig, "fig5_blind_2026")


def fig_selective() -> Path | None:
    """Risk-coverage on the 2026 cells: which signal best tells when to abstain."""
    f = Path("docs/results_selective_2026.json")
    if not f.exists():
        return None
    res = json.loads(f.read_text())
    grid = list(res["grid"])
    curves = res["mean_relative_curve"]
    style = {  # label, colour, line style, marker
        "random": ("random order", GREY, (0, (1, 1.5)), None),
        "age": ("age of last image", ORANGE, (0, (4, 1.5)), "s"),
        "mi": ("seed disagreement", PURPLE, (0, (2, 1)), "^"),
        "entropy": ("forecast entropy", SKY, "-", "o"),
        "tree": ("fused signals (tree)", BLUE, "-", "D"),
        "oracle": ("oracle", BLACK, (0, (0.6, 1.2)), None),
    }
    fig, ax = plt.subplots(figsize=(COL, 2.35))
    for k, (lab, c, ls, mk) in style.items():
        y = curves[k]
        ax.plot(
            grid,
            y,
            color=c,
            ls=ls,
            lw=2.6 if k == "entropy" else 1.0,
            label=lab,
            marker=mk,
            markevery=(3, 7) if k == "entropy" else 7,
            markersize=3.2,
            zorder=3 if k == "tree" else 2,
        )
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, None)
    ax.set_xlabel("coverage (share of cell-windows kept)")
    ax.set_ylabel("Brier on kept / Brier on all")
    ax.grid(True, axis="both")
    ax.tick_params(axis="y", length=2.5)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2, handlelength=2.4)
    fig.subplots_adjust(left=0.15, right=0.98, top=0.76, bottom=0.17)
    return save(fig, "fig7_selective")


def main() -> None:
    bias = load_bias()
    print("basins with label-bias results:", list(bias))
    for f in (
        fig_concept(bias),
        fig_africa(bias),
        fig_synthetic(),
        fig_blind(),
        fig_selective(),
    ):
        if f is not None:
            print(f)


if __name__ == "__main__":
    main()
