"""Record a short tour of the AfriFlood Explorer web app (headless Chrome + ffmpeg).

    afriflood serve &                       # the app must be running
    python scripts/make_ui_tour.py --basin benoue --start 2024-07-20 --end 2024-09-20

Every frame is a real screenshot of the app at a shareable URL
(``#basin/date/horizon/layers``). Writes ``assets/figures/explorer-tour.{gif,mp4}``.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tempfile
from datetime import date, timedelta
from pathlib import Path

CHROMES = ("google-chrome", "chromium", "chromium-browser")


def shoot(chrome: str, url: str, out: Path, size: str, wait_ms: int) -> None:
    subprocess.run(
        [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--hide-scrollbars",
            f"--window-size={size}",
            f"--virtual-time-budget={wait_ms}",
            f"--screenshot={out}",
            url,
        ],
        check=True,
        capture_output=True,
        timeout=120,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/")
    ap.add_argument("--basin", default="benoue")
    ap.add_argument("--start", default="2024-07-20")
    ap.add_argument("--end", default="2024-09-20")
    ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--size", default="1280,800")
    ap.add_argument("--out", default="assets/figures")
    args = ap.parse_args()

    chrome = next((shutil.which(c) for c in CHROMES if shutil.which(c)), None)
    if not chrome:
        raise SystemExit("needs Chrome or Chromium")
    base = args.url.rstrip("/") + "/"
    seq: list[tuple[str, float]] = [(base, 2.5)]  # (url, seconds on screen)
    t0, t1 = date.fromisoformat(args.start), date.fromisoformat(args.end)
    d = t0
    while d <= t1:
        seq.append((f"{base}#{args.basin}/{d}/7/forecast,s1,rivers", 0.35))
        d += timedelta(days=args.step)
    seq[1] = (seq[1][0], 2.0)  # linger on the first basin view
    seq[-1] = (seq[-1][0], 1.5)
    peak = f"{base}#{args.basin}/{t1 - timedelta(days=10)}/7"
    seq += [
        (
            f"{peak}/forecast,s1,s2,blind,rivers",
            2.5,
        ),  # add optical layers + cloud blind spots
        (f"{peak}/s1,s2,blind,rivers", 2.5),  # observations alone
    ]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        lines = []
        for k, (url, secs) in enumerate(seq):
            png = Path(tmp) / f"s{k:03d}.png"
            shoot(chrome, url, png, args.size, 9000 if k < 2 else 5000)
            lines += [f"file '{png}'", f"duration {secs}"]
            print(f"{k + 1}/{len(seq)} {url}", flush=True)
        lines.append(f"file '{png}'")  # concat demuxer needs the last file twice
        lst = Path(tmp) / "list.txt"
        lst.write_text("\n".join(lines) + "\n")
        ff = shutil.which("ffmpeg") or "ffmpeg"
        mp4, gif, pal = (
            out / "explorer-tour.mp4",
            out / "explorer-tour.gif",
            Path(tmp) / "p.png",
        )
        cat = [
            ff,
            "-y",
            "-loglevel",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(lst),
        ]
        subprocess.run(
            [
                *cat,
                "-vf",
                "fps=12,format=yuv420p",
                "-c:v",
                "libx264",
                "-crf",
                "22",
                "-movflags",
                "+faststart",
                str(mp4),
            ],
            check=True,
        )
        vf = "fps=8,scale=960:-1:flags=lanczos"
        subprocess.run(
            [*cat, "-vf", f"{vf},palettegen=max_colors=128", str(pal)], check=True
        )
        subprocess.run(
            [
                *cat,
                "-i",
                str(pal),
                "-lavfi",
                f"{vf}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4",
                str(gif),
            ],
            check=True,
        )
    for p in (gif, mp4):
        print(f"{p}  {p.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
