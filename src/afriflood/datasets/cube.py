"""Core data container and PyTorch dataset for gridded flood forecasting.

A :class:`FloodCube` holds everything a forecast needs on a fixed analysis grid,
for several regions, with **three separate notions of truth/visibility**:

``flood``      the latent flood state (only known for synthetic benchmarks);
``obs_mask``   whether the label source (e.g. satellite) actually saw the cell;
``rain_mask``  whether the rainfall predictor was available at that cell-day.

Keeping them apart is the point: a cloud-obscured day is *unobserved*, not dry.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

HORIZONS: tuple[int, ...] = (1, 3, 7)
PAST_DAYS = 7
MAX_LEAD = max(HORIZONS)

# Channel layout produced by FloodTileDataset, grouped by modality so models can
# apply modality-level dropout / availability gating.
MODALITIES: dict[str, int] = {
    "rain_past": PAST_DAYS,  # log1p observed rainfall, last 7 days (0 where missing)
    "rain_past_missing": PAST_DAYS,  # 1 where the rainfall product is missing
    "rain_forecast": len(HORIZONS),  # log1p forecast accumulations for 1/3/7 days
    "antecedent": 1,  # log1p 30-day observed accumulation (nan-aware mean x 30)
    "static": 3,  # elevation, log upstream area (v2) / wetness (v1), imperviousness
    "recent_obs": 2,  # max observed flood in last 3 days, fraction observed
    "season": 2,  # sin/cos day of year
}


def channel_slices() -> dict[str, slice]:
    out, start = {}, 0
    for name, size in MODALITIES.items():
        out[name] = slice(start, start + size)
        start += size
    return out


N_CHANNELS = sum(MODALITIES.values())


@dataclass
class FloodCube:
    """Gridded multi-region flood dataset (arrays are ``(region, time, H, W)``)."""

    rain_obs: np.ndarray  # float32, NaN where the rainfall product is missing
    rain_fcst: np.ndarray  # float32 (region, time, len(HORIZONS), H, W)
    static: np.ndarray  # float32 (region, 3, H, W)
    flood: np.ndarray  # uint8 latent truth (all-zero / unknown for real data)
    obs_mask: np.ndarray  # bool, label source observed the cell-day
    region_names: list[str]
    start_doy: int = 1
    has_oracle: bool = True
    meta: dict = field(default_factory=dict)
    # Drainage graph (e.g. HydroSHEDS / D8): flat index of each cell's downstream
    # receiver, -1 where water leaves the domain or the cell is a pit. (region, H*W)
    receiver: np.ndarray | None = None

    @property
    def n_regions(self) -> int:
        return self.rain_obs.shape[0]

    @property
    def n_days(self) -> int:
        return self.rain_obs.shape[1]

    @property
    def shape(self) -> tuple[int, int]:
        return self.rain_obs.shape[2], self.rain_obs.shape[3]

    def valid_issue_days(self) -> np.ndarray:
        """Issue days with a full 30-day history and a full 7-day label window."""
        return np.arange(30, self.n_days - MAX_LEAD)

    # -- persistence ---------------------------------------------------------
    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        # write-then-rename so concurrent jobs never read a half-written file
        tmp = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
        np.savez_compressed(
            tmp,
            rain_obs=self.rain_obs,
            rain_fcst=self.rain_fcst,
            static=self.static,
            flood=self.flood,
            obs_mask=self.obs_mask,
            region_names=np.array(self.region_names),
            start_doy=self.start_doy,
            has_oracle=self.has_oracle,
            **({} if self.receiver is None else {"receiver": self.receiver}),
        )
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str | Path) -> FloodCube:
        z = np.load(path, allow_pickle=False)
        return cls(
            rain_obs=z["rain_obs"],
            rain_fcst=z["rain_fcst"],
            static=z["static"],
            flood=z["flood"],
            obs_mask=z["obs_mask"],
            region_names=[str(n) for n in z["region_names"]],
            start_doy=int(z["start_doy"]),
            has_oracle=bool(z["has_oracle"]),
            receiver=z["receiver"] if "receiver" in z.files else None,
        )


def window_labels(
    cube: FloodCube, region: int, day: int, min_obs_days: int = 1
) -> dict[str, np.ndarray]:
    """Labels for "a flood occurs within (day, day + h]" for each horizon.

    Returns ``(len(HORIZONS), H, W)`` arrays:

    - ``y_true``  latent-truth label (oracle; synthetic only)
    - ``y_obs``   what an observation-based label pipeline would record
    - ``m_obs``   1 where ``y_obs`` is usable: an observed flood, or a negative
      backed by at least ``min_obs_days`` clear observations in the window
      (negatives remain noisy: a flood can occur between two clear passes)
    - ``y_naive`` the common practice: unobserved treated as "no flood"
    """
    H, W = cube.shape
    k = len(HORIZONS)
    y_true = np.zeros((k, H, W), np.float32)
    y_obs = np.zeros((k, H, W), np.float32)
    m_obs = np.zeros((k, H, W), np.float32)
    for i, h in enumerate(HORIZONS):
        f = cube.flood[region, day + 1 : day + 1 + h]
        o = cube.obs_mask[region, day + 1 : day + 1 + h]
        y_true[i] = f.max(0)
        seen_pos = (f & o).max(0)
        y_obs[i] = seen_pos
        m_obs[i] = np.maximum(seen_pos, o.sum(0) >= min_obs_days)
    return {"y_true": y_true, "y_obs": y_obs, "m_obs": m_obs, "y_naive": y_obs.copy()}


def build_inputs(cube: FloodCube, region: int, day: int) -> np.ndarray:
    """Assemble the ``(N_CHANNELS, H, W)`` input tensor available at issue time.

    Only information at or before ``day`` enters, except the rainfall *forecast*,
    which is itself an issue-time product.
    """
    sl = channel_slices()
    H, W = cube.shape
    x = np.zeros((N_CHANNELS, H, W), np.float32)
    past = cube.rain_obs[region, day - PAST_DAYS + 1 : day + 1]
    miss = np.isnan(past)
    x[sl["rain_past"]] = np.log1p(np.nan_to_num(past, nan=0.0))
    x[sl["rain_past_missing"]] = miss
    x[sl["rain_forecast"]] = np.log1p(cube.rain_fcst[region, day])
    ante = cube.rain_obs[region, day - 29 : day + 1]
    with np.errstate(invalid="ignore"):
        ante_mean = np.nanmean(ante, axis=0) if not np.all(np.isnan(ante)) else None
    x[sl["antecedent"]] = (
        0.0
        if ante_mean is None
        else np.log1p(np.nan_to_num(ante_mean, nan=0.0) * 30)[None]
    )
    x[sl["static"]] = cube.static[region]
    f = cube.flood[region, day - 2 : day + 1]
    o = cube.obs_mask[region, day - 2 : day + 1]
    x[sl["recent_obs"]][0] = (f & o).max(0)
    x[sl["recent_obs"]][1] = o.mean(0)
    doy = (cube.start_doy + day) % 365
    x[sl["season"]][0] = np.sin(2 * np.pi * doy / 365)
    x[sl["season"]][1] = np.cos(2 * np.pi * doy / 365)
    return x


class FloodTileDataset(Dataset):
    """``(region, issue_day)`` samples over full region tiles.

    Each item is a dict with ``x`` ``(C,H,W)``, ``y_true``/``y_obs``/``m_obs``
    ``(3,H,W)``, an evaluation ``pixel_mask`` ``(H,W)`` (spatial split), and ids.
    """

    def __init__(
        self,
        cube: FloodCube,
        index: list[tuple[int, int]],
        pixel_masks: dict[int, np.ndarray] | None = None,
        min_obs_days: int = 1,
    ) -> None:
        self.cube = cube
        self.index = list(index)
        self.pixel_masks = pixel_masks or {}
        self.min_obs_days = min_obs_days

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        region, day = self.index[i]
        x = build_inputs(self.cube, region, day)
        labels = window_labels(self.cube, region, day, self.min_obs_days)
        H, W = self.cube.shape
        pm = self.pixel_masks.get(region, np.ones((H, W), bool))
        item = {k: torch.from_numpy(v) for k, v in labels.items()}
        item["x"] = torch.from_numpy(x)
        item["pixel_mask"] = torch.from_numpy(pm.astype(np.float32))
        item["region"] = torch.tensor(region)
        item["day"] = torch.tensor(day)
        if self.cube.receiver is not None:
            item["receiver"] = torch.from_numpy(
                self.cube.receiver[region].astype(np.int64)
            )
        return item
