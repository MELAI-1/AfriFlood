"""Collect the per-basin outputs of `afriflood blindtest` into one report.

    python scripts/blind_report.py --runs runs/blind_2026_ext \
        --manifest docs/blind_test_2026_ext.json --protocol blind_test_2026_ext.md \
        --out docs/results_blind_2026_ext --title "Blind test on 2026, extended"

Writes <out>.json (the raw per-basin outputs, unchanged) and <out>.md (tables
only: every basin, lead and metric). The written summary at the top of the
markdown is left to the author and kept between runs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

NAMES = {
    "benoue": "Bénoué",
    "ubangi": "Ubangi",
    "shire": "Lower Shire",
    "logone": "Logone",
    "sudd": "Sudd",
    "shabelle": "Shabelle",
    "okavango": "Okavango",
    "niger_lokoja": "Niger–Benue (Lokoja)",
    "oti": "Oti",
    "lower_limpopo": "Lower Limpopo",
}
LEADS = ("1d", "3d", "7d")
SUMMARY_START = "<!-- summary -->"
SUMMARY_END = "<!-- /summary -->"


def _ci(ci: list[float]) -> str:
    mark = "✓" if ci[0] > 0 else "✗" if ci[1] < 0 else "·"
    return f"{mark} [{ci[0]:+.3f}, {ci[1]:+.3f}]"


def _order(results: dict) -> list[str]:
    known = [b for b in NAMES if b in results]
    return known + sorted(b for b in results if b not in NAMES)


def tables(results: dict) -> str:
    basins = _order(results)
    name = lambda b: NAMES.get(b, b)  # noqa: E731
    out = ["## Primary outcome: 3-day PR-AUC", ""]
    out += [
        "| Basin | Network | Climatology | Persistence | Net − clim. (95 % CI) "
        "| Net − pers. (95 % CI) | Beats both? |",
        "|---|---|---|---|---|---|---|",
    ]
    for b in basins:
        s = results[b]["horizons"]["3d"]["scores"]
        c = s["model_minus_climatology"]["pr_auc_ci"]
        p = s["model_minus_persistence"]["pr_auc_ci"]
        both = "yes" if c[0] > 0 and p[0] > 0 else "no"
        out.append(
            f"| {name(b)} | {s['model']['pr_auc']:.3f} | {s['climatology']['pr_auc']:.3f} "
            f"| {s['persistence']['pr_auc']:.3f} | [{c[0]:+.3f}, {c[1]:+.3f}] "
            f"| [{p[0]:+.3f}, {p[1]:+.3f}] | {both} |"
        )

    out += ["", "## Network against gradient boosting", ""]
    out += [
        "Paired 95 % intervals of network minus gradient boosting; ✓ network better, "
        "✗ gradient boosting better, · no significant difference.",
        "",
        "| Basin | Lead | Network PR-AUC | GBDT PR-AUC | PR-AUC difference | Brier-skill difference |",
        "|---|---|---|---|---|---|",
    ]
    for b in basins:
        for L in LEADS:
            g = results[b].get("net_vs_gbdt", {}).get(L)
            if not g:
                continue
            d = g["model_minus_gbdt"]
            out.append(
                f"| {name(b)} | {L} | {g['model']['pr_auc']:.3f} | {g['gbdt']['pr_auc']:.3f} "
                f"| {_ci(d['pr_auc_ci'])} | {_ci(d['bss_ci'])} |"
            )

    out += ["", "## Secondary outcomes", ""]
    out += [
        "95 % intervals of the difference; ✓ when above 0, ✗ when below 0, · when they include 0.",
        "",
        "| Basin | Lead | PR-AUC vs clim. | PR-AUC vs pers. | Brier skill vs clim. | Brier skill vs pers. |",
        "|---|---|---|---|---|---|",
    ]
    for b in basins:
        for L in LEADS:
            s = results[b]["horizons"][L]["scores"]
            mc, mp = s["model_minus_climatology"], s["model_minus_persistence"]
            out.append(
                f"| {name(b)} | {L} | {_ci(mc['pr_auc_ci'])} | {_ci(mp['pr_auc_ci'])} "
                f"| {_ci(mc['bss_ci'])} | {_ci(mp['bss_ci'])} |"
            )

    out += ["", "## Calibration and uncertainty range", ""]
    out += [
        "| Basin | Lead | Base rate | Network Brier skill | ECE | Bins with observed rate inside the ensemble range |",
        "|---|---|---|---|---|---|",
    ]
    for b in basins:
        for L in LEADS:
            h = results[b]["horizons"][L]
            cal = h["calibration"]
            out.append(
                f"| {name(b)} | {L} | {h['base_rate']:.3f} | {h['scores']['model']['bss']:.2f} "
                f"| {cal['ece']:.3f} | {cal['bins_inside_ensemble_range']} |"
            )
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--protocol", required=True, help="protocol doc, relative to docs/")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--title", required=True)
    args = ap.parse_args()

    results = {
        p.stem: json.loads(p.read_text()) for p in sorted(args.runs.glob("*.json"))
    }
    if not results:
        raise SystemExit(f"no results in {args.runs}")
    manifest = json.loads(args.manifest.read_text())
    frozen = set(manifest.get("basins", manifest))
    missing = sorted(b for b in frozen if b not in results and b in NAMES)
    if missing:
        raise SystemExit(f"basins frozen but not scored: {', '.join(missing)}")

    json_path = args.out.with_suffix(".json")
    md_path = args.out.with_suffix(".md")
    json_path.write_text(json.dumps(results, indent=1) + "\n")

    summary = f"{SUMMARY_START}\n(summary to write)\n{SUMMARY_END}"
    if md_path.exists():
        old = md_path.read_text()
        if SUMMARY_START in old and SUMMARY_END in old:
            a = old.index(SUMMARY_START)
            summary = old[a : old.index(SUMMARY_END) + len(SUMMARY_END)]

    r0 = next(iter(results.values()))
    checks = all(
        r["future_blindness"]["passed"]
        and r.get("gbdt", {}).get("future_blindness", {}).get("passed", True)
        for r in results.values()
    )
    head = [
        f"# {args.title}: results",
        "",
        f"Run once by `afriflood blindtest`, as frozen in [{args.protocol}]({args.protocol})",
        f"(manifest [{args.manifest.name}]({args.manifest.name})). Raw outputs:",
        f"[{json_path.name}]({json_path.name}). Nothing was changed after the freeze.",
        "",
        f"Issue days: {r0['period'][0]} → {r0['period'][1]}; {r0['issue_days']} per basin.",
        "Look-ahead check (network and gradient boosting): "
        + (
            "passed in every basin (difference 0)."
            if checks
            else "**FAILED in at least one basin.**"
        ),
        "",
        "## Summary",
        "",
        summary,
        "",
        "",
    ]
    md_path.write_text("\n".join(head) + tables(results))
    print(f"wrote {json_path} and {md_path} ({len(results)} basins)")


if __name__ == "__main__":
    main()
