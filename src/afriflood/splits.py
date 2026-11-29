"""Leakage-aware train/validation/test splits.

Three axes, combinable:

- **temporal**: chronological train < val < test, with a gap of ``MAX_LEAD`` days
  between periods so label windows never straddle a boundary;
- **regional**: leave-region(s)-out — test regions contribute nothing to training;
- **spatial blocks**: within-region blocks with a buffer of excluded pixels so
  convolutional receptive fields of training pixels do not cover test labels.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from afriflood.datasets.cube import MAX_LEAD, FloodCube


@dataclass
class Split:
    """Sample indices ``(region, issue_day)`` plus per-region pixel masks."""

    train: list[tuple[int, int]]
    val: list[tuple[int, int]]
    test: list[tuple[int, int]]
    train_pixels: dict[int, np.ndarray] = field(default_factory=dict)
    test_pixels: dict[int, np.ndarray] = field(default_factory=dict)
    description: str = ""

    def summary(self) -> dict[str, int | str]:
        return {
            "train": len(self.train),
            "val": len(self.val),
            "test": len(self.test),
            "description": self.description,
        }


def temporal_periods(
    cube: FloodCube, train_frac: float = 0.42, val_frac: float = 0.08
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chronological issue-day ranges with ``MAX_LEAD``-day gaps between them."""
    days = cube.valid_issue_days()
    n = len(days)
    a = int(n * train_frac)
    b = int(n * (train_frac + val_frac))
    train = days[: a - MAX_LEAD]
    val = days[a : b - MAX_LEAD]
    test = days[b:]
    return train, val, test


def spatial_block_masks(
    shape: tuple[int, int],
    block: int,
    test_frac: float,
    buffer: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Random block assignment; training pixels exclude a buffer around test blocks."""
    H, W = shape
    by, bx = -(-H // block), -(-W // block)
    n_blocks = by * bx
    n_test = max(1, int(round(n_blocks * test_frac)))
    test_ids = rng.choice(n_blocks, n_test, replace=False)
    block_id = (np.arange(H)[:, None] // block) * bx + (np.arange(W)[None, :] // block)
    test = np.isin(block_id, test_ids)
    if buffer > 0:
        from scipy.ndimage import binary_dilation

        grown = binary_dilation(test, iterations=buffer)
    else:
        grown = test
    return ~grown, test


def make_split(
    cube: FloodCube,
    protocol: str,
    test_regions: list[str] | None = None,
    train_fraction: float = 1.0,
    block: int = 12,
    block_test_frac: float = 0.25,
    buffer: int = 4,
    seed: int = 0,
) -> Split:
    """Build a split.

    ``protocol``:
      - ``"temporal"``: all non-test regions, future test period, all pixels.
      - ``"lro"`` (leave-region-out): train on other regions, test on
        ``test_regions`` in the future test period.
      - ``"spatial"``: same regions, held-out spatial blocks, future test period.

    ``train_fraction`` < 1 subsamples training issue days (low-data experiments).
    """
    rng = np.random.default_rng(seed)
    names = cube.region_names
    test_regions = test_regions or []
    unknown = set(test_regions) - set(names)
    if unknown:
        raise ValueError(f"unknown regions: {sorted(unknown)}")
    held = [names.index(n) for n in test_regions]
    t_train, t_val, t_test = temporal_periods(cube)

    if protocol == "lro":
        if not held:
            raise ValueError("lro protocol requires test_regions")
        src = [r for r in range(cube.n_regions) if r not in held]
        dst = held
    elif protocol in {"temporal", "spatial"}:
        src = [r for r in range(cube.n_regions) if r not in held]
        dst = src
    else:
        raise ValueError(f"unknown protocol {protocol!r}")

    train_days = t_train
    if train_fraction < 1.0:
        k = max(1, int(len(t_train) * train_fraction))
        train_days = np.sort(rng.choice(t_train, k, replace=False))

    train = [(r, int(d)) for r in src for d in train_days]
    val = [(r, int(d)) for r in src for d in t_val]
    test = [(r, int(d)) for r in dst for d in t_test]

    split = Split(train, val, test, description=f"{protocol} test={test_regions}")
    if protocol == "spatial":
        for r in src:
            tr, te = spatial_block_masks(
                cube.shape, block, block_test_frac, buffer, rng
            )
            split.train_pixels[r] = tr
            split.test_pixels[r] = te
    check_no_leakage(split)
    return split


def check_no_leakage(split: Split) -> None:
    """Raise if label windows overlap across train/test or test pixels are trained on."""
    train_days = {d for _, d in split.train}
    test_days = {d for _, d in split.test}
    if train_days and test_days:
        if max(train_days) + MAX_LEAD >= min(test_days):
            raise AssertionError(
                "temporal leakage: train label window reaches test period"
            )
    for r, test_mask in split.test_pixels.items():
        tr = split.train_pixels.get(r)
        if tr is not None and np.any(tr & test_mask):
            raise AssertionError(f"spatial leakage in region {r}")
