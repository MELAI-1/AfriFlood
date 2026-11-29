"""Run pre-registered hypothesis H3 on the real Bénoué cube.

python scripts/run_h3.py            # full run -> runs/h3_benoue/
python scripts/run_h3.py --smoke    # 1 epoch, 1 seed, quick check
"""

from __future__ import annotations

import argparse

from afriflood.experiments.h3 import run_h3


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default="benoue")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    base = f"data/processed/{args.region}-real"
    if args.smoke:
        run_h3(
            f"{base}-s1.npz",
            f"{base}-s2.npz",
            f"runs/h3_{args.region}_smoke",
            seeds=(0,),
            train_cfg={"epochs": 1},
            n_boot=200,
        )
    else:
        run_h3(f"{base}-s1.npz", f"{base}-s2.npz", f"runs/h3_{args.region}")


if __name__ == "__main__":
    main()
