"""Animate one flood season: forecast vs what radar and optical satellites saw.

    python scripts/make_video.py --basin benoue --start 2024-07-01 --end 2024-10-20

Writes ``assets/figures/<basin>-season.gif`` (small, for the README) and
``.mp4`` (sharper, for GitHub's video player or slides). Frames come straight
from the served basin and trained model (``afriflood train``), on a hillshade
of the basin's own elevation, so the result needs no map tiles or browser.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from datetime import date, timedelta
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LightSource, LinearSegmentedColormap  # noqa: E402

from afriflood.service.model import ForecastModel  # noqa: E402
from afriflood.service.store import BasinStore  # noqa: E402
from afriflood.viz import apply_style  # noqa: E402

WATER, DEEP, S1, S2 = "#1f7ae0", "#0b3d91", "#eb6834", "#1baf7a"
INK, MUTED, CLOUD = "#15212e", "#6b7785", "#9aa3ae"
FORECAST = LinearSegmentedColormap.from_list(
    "fc", [(0.81, 0.89, 0.98, 0.0), (0.81, 0.89, 0.98, 0.55), WATER, DEEP]
)


def hillshade(elev: np.ndarray) -> np.ndarray:
    ls = LightSource(azdeg=315, altdeg=40)
    return 0.62 + 0.38 * ls.hillshade(elev.astype(float), vert_exag=25)  # light relief


def rgba(mask: np.ndarray, color: str, alpha: float = 0.95) -> np.ndarray:
    c = matplotlib.colors.to_rgba(color)
    out = np.zeros((*mask.shape, 4))
    out[mask > 0] = (*c[:3], alpha)
    return out


def frame(fig, axes, b, model, day, shade, rivers, ts, h_idx, horizon, name):
    for ax in axes:
        ax.clear()
    ax_fc, ax_obs, ax_ts = axes
    g = b.meta["grid"]
    ext = (g["west"], g["east"], g["south"], g["north"])
    p = model.predict(b, day)["mean"][h_idx]
    f1, _ = b.window("s1", day, horizon)
    f2, o2 = b.window("s2", day, horizon)
    issued = b.date_of(day)
    for ax in (ax_fc, ax_obs):
        ax.imshow(
            shade, cmap="gray", vmin=0, vmax=1, extent=ext, interpolation="bilinear"
        )
        ax.imshow(rgba(rivers, "#4a5a70", 0.55), extent=ext, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    ax_fc.imshow(
        np.sqrt(np.clip(p, 0, 1)),  # same square-root ramp as the web app
        cmap=FORECAST,
        vmin=0,
        vmax=1,
        extent=ext,
        interpolation="nearest",
    )
    ax_fc.set_title(
        f"Forecast issued {issued:%d %b %Y}, next {horizon} days",
        loc="left",
        fontsize=11,
        color=INK,
    )
    pass1 = b.acquisitions("s1", day, horizon)
    pass2 = b.acquisitions("s2", day, horizon)
    if pass2:  # hatch only where an optical image existed but saw nothing (clouds)
        hidden = (o2 == 0) & ((np.indices(o2.shape).sum(0) % 3) == 0)
        ax_obs.imshow(rgba(hidden, CLOUD, 0.45), extent=ext, interpolation="nearest")
    ax_obs.imshow(rgba(f2, S2), extent=ext, interpolation="nearest")
    ax_obs.imshow(rgba(f1, S1), extent=ext, interpolation="nearest")

    def days(ps):
        return ", ".join(
            date.fromisoformat(a["date"]).strftime("%d %b") for a in ps[:3]
        )

    r = (
        f"radar passes {days(pass1)}: {int(f1.sum())} flooded cells"
        if pass1
        else "no radar pass"
    )
    o = (
        f"optical saw {o2.mean():.0%} of the basin, {int(f2.sum())} flooded"
        if pass2
        else "no optical image"
    )
    ax_obs.set_title(
        f"Seen in those {horizon} days: {r}\n{o}", loc="left", fontsize=10.5, color=INK
    )
    # timeline: basin rain with a cursor on the issue date
    dates, rain = ts["dates"], np.array(ts["rain"])
    x = np.arange(len(dates))
    ax_ts.bar(x, rain, width=0.9, color=WATER, linewidth=0)
    i = (issued - ts["start"]).days
    ax_ts.axvline(i, color="#f0642b", lw=2)
    ax_ts.set_xlim(-1, len(dates))
    top = max(rain.max(), 1) * 1.15
    ax_ts.set_ylim(0, top)
    ax_ts.set_yticks([])
    months = [k for k, d in enumerate(dates) if d.day == 1]
    ax_ts.set_xticks(
        months, [dates[k].strftime("%b") for k in months], fontsize=9, color=MUTED
    )
    for s in ("top", "right", "left"):
        ax_ts.spines[s].set_visible(False)
    ax_ts.text(
        0,
        top,
        f"basin-mean rain, mm/day (max {rain.max():.0f})",
        fontsize=9,
        color=MUTED,
        va="top",
    )
    fig.suptitle(
        f"AfriFlood · {name}",
        x=0.012,
        ha="left",
        fontsize=14,
        fontweight="bold",
        color=INK,
    )
    fig.text(
        0.988,
        0.965,
        "research hindcast · not an official warning",
        ha="right",
        fontsize=9,
        color=MUTED,
    )
    fig.text(
        0.012,
        0.012,
        "blue: forecast flood probability (square-root scale, 100% darkest)   orange: radar (Sentinel-1) flood   "
        "green: optical (Sentinel-2) flood   grey hatch: hidden from optical by clouds",
        fontsize=8.5,
        color=MUTED,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--basin", default="benoue")
    ap.add_argument("--start", default="2024-07-01")
    ap.add_argument("--end", default="2024-10-20")
    ap.add_argument("--step", type=int, default=2, help="days between frames")
    ap.add_argument("--horizon", type=int, default=7, choices=[1, 3, 7])
    ap.add_argument("--fps", type=int, default=6)
    ap.add_argument("--out", default="assets/figures")
    args = ap.parse_args()

    apply_style()
    store = BasinStore()
    b = store.get(args.basin)
    model = ForecastModel.load(store.settings.model_dir / args.basin / "model.pt")
    name = store.describe(args.basin)["name"]
    shade = hillshade(np.asarray(b._arr("static")[0]))
    rivers = np.asarray(b.rivers())
    t0, t1 = date.fromisoformat(args.start), date.fromisoformat(args.end)
    d0, d1 = b.day_index(t0), b.day_index(t1)
    raw = b.timeseries
    ts = {
        "start": t0,
        "dates": [t0 + timedelta(days=k) for k in range(d1 - d0 + 1)],
        "rain": [v or 0 for v in raw["rain_mm"][d0 : d1 + 1]],
    }
    h_idx = [1, 3, 7].index(args.horizon)

    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    gs = fig.add_gridspec(
        2,
        2,
        height_ratios=[4.2, 1],
        left=0.012,
        right=0.988,
        top=0.9,
        bottom=0.075,
        wspace=0.03,
        hspace=0.12,
    )
    axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, :]),
    ]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for k, day in enumerate(range(d0, d1 + 1, args.step)):
            frame(
                fig, axes, b, model, day, shade, rivers, ts, h_idx, args.horizon, name
            )
            fig.savefig(f"{tmp}/f{k:04d}.png")
        mp4 = out / f"{args.basin}-season.mp4"
        gif = out / f"{args.basin}-season.gif"
        ff = shutil.which("ffmpeg") or "ffmpeg"
        subprocess.run(
            [
                ff,
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(args.fps),
                "-i",
                f"{tmp}/f%04d.png",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "20",
                "-movflags",
                "+faststart",
                str(mp4),
            ],
            check=True,
        )
        pal = f"{tmp}/pal.png"
        scale = f"fps={args.fps},scale=900:-1:flags=lanczos"
        subprocess.run(
            [
                ff,
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(args.fps),
                "-i",
                f"{tmp}/f%04d.png",
                "-vf",
                f"{scale},palettegen=max_colors=96",
                pal,
            ],
            check=True,
        )
        subprocess.run(
            [
                ff,
                "-y",
                "-loglevel",
                "error",
                "-framerate",
                str(args.fps),
                "-i",
                f"{tmp}/f%04d.png",
                "-i",
                pal,
                "-lavfi",
                f"{scale}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4",
                str(gif),
            ],
            check=True,
        )
    plt.close(fig)
    for p in (gif, mp4):
        print(f"{p}  {p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
