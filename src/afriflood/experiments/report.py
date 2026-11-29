"""Paper-ready tables and figures from a run's metrics."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from afriflood.viz import METHOD_STYLE, apply_style, method_style

HEADLINE = ["pr_auc", "bss", "ece", "roc_auc"]


def aggregate(rows: list[dict]) -> list[dict]:
    """Mean over seeds; CI bounds averaged too (seed variance reported separately)."""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        groups[
            (r["protocol"], r["scenario"], r["method"], r["horizon"], r["target"])
        ].append(r)
    out = []
    for (proto, scen, meth, h, tgt), rs in groups.items():
        agg = {
            "protocol": proto,
            "scenario": scen,
            "method": meth,
            "horizon": h,
            "target": tgt,
            "n_seeds": len(rs),
            "n": rs[0]["n"],
            "base_rate": rs[0]["base_rate"],
        }
        for k in rs[0]:
            if isinstance(rs[0][k], float) and k not in agg:
                vals = np.array([r[k] for r in rs], float)
                agg[k] = float(np.nanmean(vals))
                if k in HEADLINE and len(rs) > 1:
                    agg[f"{k}_seed_sd"] = float(np.nanstd(vals, ddof=1))
        out.append(agg)
    return out


def markdown_tables(agg: list[dict], methods: list[str]) -> str:
    lines = [
        "# Results",
        "",
        "Mean over seeds; [95% block-bootstrap CI]. `observed` = scored on observable",
        "labels only (what a real study can measure); `oracle` = scored on latent truth",
        "(synthetic benchmark only). Higher is better except ECE.",
        "",
    ]
    keys = sorted({(a["protocol"], a["scenario"], a["target"]) for a in agg})
    for proto, scen, tgt in keys:
        lines += [
            f"## {proto} · {scen} · {tgt}",
            "",
            "| Method | "
            + " | ".join(f"PR-AUC@{h}d" for h in (1, 3, 7))
            + " | BSS@3d | ECE@3d |",
            "|---|" + "---:|" * 5,
        ]
        for m in methods:
            cell = {
                a["horizon"]: a
                for a in agg
                if (a["protocol"], a["scenario"], a["target"], a["method"])
                == (proto, scen, tgt, m)
            }
            if not cell:
                continue
            pr = [
                f"{cell[h]['pr_auc']:.3f} [{cell[h]['pr_auc_lo']:.3f}, {cell[h]['pr_auc_hi']:.3f}]"
                for h in (1, 3, 7)
            ]
            lines.append(
                f"| {m} | "
                + " | ".join(pr)
                + f" | {cell[3]['bss']:.3f} | {cell[3]['ece']:.4f} |"
            )
        base = next(
            a["base_rate"]
            for a in agg
            if (a["protocol"], a["scenario"], a["target"], a["horizon"])
            == (proto, scen, tgt, 3)
        )
        lines += ["", f"_3-day base rate: {base:.4f}_", ""]
    return "\n".join(lines)


def fig_skill(agg: list[dict], methods: list[str], out: Path) -> None:
    import matplotlib.pyplot as plt

    apply_style()
    protos = list(dict.fromkeys(a["protocol"] for a in agg))
    fig, axes = plt.subplots(
        1, len(protos), figsize=(4.2 * len(protos), 3.4), sharey=True, squeeze=False
    )
    shown = [m for m in methods if m in METHOD_STYLE]
    for ax, proto in zip(axes[0], protos, strict=True):
        for j, m in enumerate(shown):
            sel = sorted(
                (
                    a
                    for a in agg
                    if a["protocol"] == proto
                    and a["method"] == m
                    and a["scenario"] == "nominal"
                    and a["target"] == "observed"
                ),
                key=lambda a: a["horizon"],
            )
            if not sel:
                continue
            st = method_style(m)
            x = np.arange(len(sel)) + (j - (len(shown) - 1) / 2) * 0.11
            y = [a["pr_auc"] for a in sel]
            lo = [a["pr_auc"] - a["pr_auc_lo"] for a in sel]
            hi = [a["pr_auc_hi"] - a["pr_auc"] for a in sel]
            ax.errorbar(
                x,
                y,
                yerr=[lo, hi],
                fmt=st["marker"],
                color=st["color"],
                ms=7,
                lw=1.5,
                capsize=0,
                label=st["label"],
                mec="white",
                mew=1.0,
            )
        ax.set_xticks(range(3), ["1 day", "3 days", "7 days"])
        ax.set_title(proto, loc="left")
        ax.set_xlabel("Lead time")
    axes[0][0].set_ylabel("PR-AUC (observed labels)")
    axes[0][-1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    fig.tight_layout()
    fig.savefig(out / "figures" / "skill_by_lead.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "figures" / "skill_by_lead.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_reliability(curves: dict, out: Path) -> None:
    import matplotlib.pyplot as plt

    apply_style()
    protos = list(dict.fromkeys(p for p, _ in curves))
    for proto in protos:
        fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.8), sharey=True)
        for ax, tgt in zip(axes, ("observed", "oracle"), strict=True):
            ax.plot([0, 1], [0, 1], color="#c3c2b7", lw=1, zorder=0)
            vmax = 0.0
            for (p, m), c in curves.items():
                if p != proto or m not in METHOD_STYLE:
                    continue
                st = method_style(m)
                rc = c[tgt]
                ax.plot(
                    rc["mean_pred"],
                    rc["frac_pos"],
                    marker=st["marker"],
                    color=st["color"],
                    lw=2,
                    ms=6,
                    label=st["label"],
                    mec="white",
                    mew=0.8,
                )
                vmax = max(vmax, rc["mean_pred"].max(), rc["frac_pos"].max())
            lim = min(1.0, vmax * 1.05)
            ax.set_xlim(0, lim)
            ax.set_ylim(0, lim)
            ax.set_title(f"{tgt} labels", loc="left")
            ax.set_xlabel("Forecast probability (3-day)")
        axes[0].set_ylabel("Observed frequency")
        axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
        fig.suptitle(f"Reliability · {proto}", x=0.01, ha="left", fontsize=11)
        fig.tight_layout()
        fig.savefig(
            out / "figures" / f"reliability_{proto}.png", dpi=200, bbox_inches="tight"
        )
        plt.close(fig)


def write_all(out: Path, rows: list[dict], curves: dict, cfg: dict) -> None:
    methods = [m["name"] for m in cfg["methods"]]
    agg = aggregate(rows)
    (out / "summary.json").write_text(json.dumps(agg, indent=2))
    (out / "results.md").write_text(markdown_tables(agg, methods))
    try:
        fig_skill(agg, methods, out)
        fig_reliability(curves, out)
    except Exception as exc:  # figures must never lose the numbers
        (out / "figures" / "ERROR.txt").write_text(repr(exc))


def _read_rows(csv_path: Path) -> list[dict]:
    import csv

    text_cols = {"protocol", "scenario", "method", "target"}
    int_cols = {"horizon", "n", "seed"}
    rows = []
    with csv_path.open() as f:
        for r in csv.DictReader(f):
            rows.append(
                {
                    k: (
                        v
                        if k in text_cols
                        else int(float(v)) if k in int_cols else float(v)
                    )
                    for k, v in r.items()
                }
            )
    return rows


def merge(run_dirs: list[Path], out: Path) -> Path:
    """Combine the ``metrics.csv`` of several runs (e.g. one SLURM job per protocol
    or seed) into one report: tables, summary and skill figure."""
    import yaml

    rows: list[dict] = []
    cfg = None
    for d in run_dirs:
        if (d / "metrics.csv").exists():
            rows += _read_rows(d / "metrics.csv")
            cfg = cfg or yaml.safe_load((d / "config.yaml").read_text())
    if not rows or cfg is None:
        raise SystemExit("no metrics.csv found in the given run directories")
    (out / "figures").mkdir(parents=True, exist_ok=True)
    methods = [m["name"] for m in cfg["methods"]]
    agg = aggregate(rows)
    import csv

    with (out / "metrics.csv").open("w", newline="") as f:  # per-seed rows, merged
        fields = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    (out / "summary.json").write_text(json.dumps(agg, indent=2))
    (out / "results.md").write_text(markdown_tables(agg, methods))
    fig_skill(agg, methods, out)
    return out


def main(argv: list[str] | None = None) -> None:
    import argparse

    ap = argparse.ArgumentParser(description="Merge AfriFlood runs into one report")
    ap.add_argument("runs", nargs="+", type=Path, help="run directories")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    print("report ->", merge(args.runs, args.out))


if __name__ == "__main__":
    main()
