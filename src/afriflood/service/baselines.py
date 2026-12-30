"""Reference forecasts the model must beat, fitted on the training period only.

- **climatology**: per cell, calendar month and horizon, how often a flood was
  observed in the training years (shrunk towards the basin-wide monthly rate
  where a cell has few observations). It knows *where* and *when* floods are
  usual, which is most of the skill on large seasonal floodplains.
- **persistence**: the cell's last satellite observation in the 30 days before
  the issue date (flooded / dry / none), turned into a probability by its
  training-period frequency for each horizon. "Tomorrow looks like the last
  image."

Both use only information available at issue time, and are scored on exactly
the same observed cells as the model. The same quantities feed the model as
:func:`history_channels`, so it starts from what the references know.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np

from afriflood.datasets.cube import HORIZONS, FloodCube, window_labels

LOOKBACK = 30  # days searched back for the last observation (persistence)
PRIOR = 5.0  # pseudo-observations pulling a cell's climatology to the basin mean
N_HISTORY = 3 + len(HORIZONS)  # last image wet, last image dry, age, climatology


def last_observed(cube: FloodCube, day: int) -> np.ndarray:
    """Per cell: 2 = last image flooded, 1 = last image dry, 0 = no image."""
    return _last(cube, day)[0]


def _last(cube: FloodCube, day: int) -> tuple[np.ndarray, np.ndarray]:
    """Last-image state (0/1/2) and its age in days (LOOKBACK if none)."""
    o = cube.obs_mask[0, day - LOOKBACK + 1 : day + 1]
    f = cube.flood[0, day - LOOKBACK + 1 : day + 1] & o
    seen = o.any(0)
    back = np.argmax(o[::-1], axis=0)  # days before the issue day
    wet = np.take_along_axis(f, (LOOKBACK - 1 - back)[None], 0)[0]
    state = np.where(seen, np.where(wet, 2, 1), 0).astype(np.int8)
    return state, np.where(seen, back, LOOKBACK).astype(np.float32)


@dataclass
class Baselines:
    # observed flood windows and observed windows, per training year:
    # {year: (12, len(HORIZONS), H, W)}
    pos: dict[int, np.ndarray] = field(repr=False)
    n: dict[int, np.ndarray] = field(repr=False)
    persist: np.ndarray  # (len(HORIZONS), 3) probability per last-image state

    @classmethod
    def fit(cls, cube: FloodCube, days: np.ndarray, dates: list[date]) -> Baselines:
        """Fit on issue ``days`` (``dates[i]`` is the calendar date of ``days[i]``)."""
        k, (H, W) = len(HORIZONS), cube.shape
        pos: dict[int, np.ndarray] = {}
        n: dict[int, np.ndarray] = {}
        ppos, pn = np.zeros((k, 3)), np.zeros((k, 3))
        for d, dt in zip(days, dates, strict=True):
            d = int(d)
            if dt.year not in pos:
                pos[dt.year] = np.zeros((12, k, H, W), np.float32)
                n[dt.year] = np.zeros((12, k, H, W), np.float32)
            lab = window_labels(cube, 0, d)
            m, y = lab["m_obs"] > 0, lab["y_obs"] > 0
            pos[dt.year][dt.month - 1] += y & m
            n[dt.year][dt.month - 1] += m
            st = last_observed(cube, d)
            for i in range(k):
                for s in range(3):
                    sel = m[i] & (st == s)
                    pn[i, s] += sel.sum()
                    ppos[i, s] += (y[i] & sel).sum()
        overall = sum(p.sum((0, 2, 3)) for p in pos.values()) / np.maximum(
            sum(c.sum((0, 2, 3)) for c in n.values()), 1
        )
        persist = np.where(pn > 0, ppos / np.maximum(pn, 1), overall[:, None])
        return cls(pos, n, persist.astype(np.float32))

    def climatology(self, exclude_year: int | None = None) -> np.ndarray:
        """``(12, len(HORIZONS), H, W)`` probabilities. ``exclude_year`` leaves
        that year out, so a training sample never sees its own label."""
        years = [y for y in self.pos if y != exclude_year] or list(self.pos)
        pos = sum(self.pos[y] for y in years)
        n = sum(self.n[y] for y in years)
        overall = pos.sum((0, 2, 3)) / np.maximum(n.sum((0, 2, 3)), 1)
        rate = np.where(
            n.sum((2, 3)) > 0,
            pos.sum((2, 3)) / np.maximum(n.sum((2, 3)), 1),
            overall[None],
        )
        return ((pos + PRIOR * rate[..., None, None]) / (n + PRIOR)).astype(np.float32)

    def predict(self, cube: FloodCube, day: int, month: int) -> dict[str, np.ndarray]:
        """``climatology`` and ``persistence`` probabilities, each ``(3, H, W)``.

        ``month`` is 0-based."""
        if not hasattr(self, "_clim"):
            self._clim = self.climatology()
        st = last_observed(cube, day)
        return {
            "climatology": self._clim[month],
            "persistence": self.persist[:, st],
        }


def history_channels(cube: FloodCube, day: int, clim_month: np.ndarray) -> np.ndarray:
    """``(N_HISTORY, H, W)`` model inputs known at issue time: the last image
    (flooded / dry one-hot, age / LOOKBACK) and the cell's flood climatology
    for the issue month at each horizon (``clim_month``, ``(3, H, W)``)."""
    state, age = _last(cube, day)
    return np.concatenate(
        [
            (state == 2)[None].astype(np.float32),
            (state == 1)[None].astype(np.float32),
            (age / LOOKBACK)[None],
            np.sqrt(clim_month),  # spreads the many small rates
        ]
    ).astype(np.float32)
