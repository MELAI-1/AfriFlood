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
the same observed cells as the model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from afriflood.datasets.cube import HORIZONS, FloodCube, window_labels

LOOKBACK = 30  # days searched back for the last observation (persistence)
PRIOR = 5.0  # pseudo-observations pulling a cell's climatology to the basin mean


def last_observed(cube: FloodCube, day: int) -> np.ndarray:
    """Per cell: 2 = last image flooded, 1 = last image dry, 0 = no image."""
    o = cube.obs_mask[0, day - LOOKBACK + 1 : day + 1]
    f = cube.flood[0, day - LOOKBACK + 1 : day + 1] & o
    seen = o.any(0)
    last = LOOKBACK - 1 - np.argmax(o[::-1], axis=0)  # index of the last image
    wet = np.take_along_axis(f, last[None], 0)[0]
    return np.where(seen, np.where(wet, 2, 1), 0).astype(np.int8)


@dataclass
class Baselines:
    clim: np.ndarray  # (12, len(HORIZONS), H, W) probabilities
    persist: np.ndarray  # (len(HORIZONS), 3) probability per last-image state

    @classmethod
    def fit(cls, cube: FloodCube, days: np.ndarray, months: np.ndarray) -> Baselines:
        """Fit on issue ``days``; ``months[i]`` is the 0-based month of ``days[i]``."""
        k, (H, W) = len(HORIZONS), cube.shape
        pos = np.zeros((12, k, H, W))
        n = np.zeros((12, k, H, W))
        ppos, pn = np.zeros((k, 3)), np.zeros((k, 3))
        for d, mo in zip(days, months, strict=True):
            d = int(d)
            lab = window_labels(cube, 0, d)
            m, y = lab["m_obs"] > 0, lab["y_obs"] > 0
            pos[mo] += y & m
            n[mo] += m
            st = last_observed(cube, d)
            for i in range(k):
                for s in range(3):
                    sel = m[i] & (st == s)
                    pn[i, s] += sel.sum()
                    ppos[i, s] += (y[i] & sel).sum()
        # basin-wide monthly rate, then the overall rate for months never seen
        overall = pos.sum((0, 2, 3)) / np.maximum(n.sum((0, 2, 3)), 1)
        rate = np.where(
            n.sum((2, 3)) > 0,
            pos.sum((2, 3)) / np.maximum(n.sum((2, 3)), 1),
            overall[None],
        )
        clim = (pos + PRIOR * rate[..., None, None]) / (n + PRIOR)
        persist = np.where(pn > 0, ppos / np.maximum(pn, 1), overall[:, None])
        return cls(clim.astype(np.float32), persist.astype(np.float32))

    def predict(self, cube: FloodCube, day: int, month: int) -> dict[str, np.ndarray]:
        """``climatology`` and ``persistence`` probabilities, each ``(3, H, W)``."""
        st = last_observed(cube, day)
        return {
            "climatology": self.clim[month],
            "persistence": self.persist[:, st],
        }
