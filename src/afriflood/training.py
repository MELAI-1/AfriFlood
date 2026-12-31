"""Training loop for gridded forecasters with observation-aware supervision."""

from __future__ import annotations

import copy
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader

from afriflood.calibration import fit_temperature
from afriflood.datasets.cube import FloodTileDataset
from afriflood.models.hazard import masked_bce


def d4_augment(batch: dict, generator: torch.Generator) -> dict:
    """Random rotation by k*90 degrees and flip, applied identically to all maps.

    Terrain has no preferred orientation; this stops the network from memorising
    the exact layout of a handful of training regions.
    """
    k = int(torch.randint(0, 4, (1,), generator=generator))
    flip = bool(torch.randint(0, 2, (1,), generator=generator))
    out = {}
    H, W = batch["x"].shape[-2:]
    if "receiver" in batch:
        # re-index the drainage graph consistently with the rotated grid
        grid = torch.rot90(torch.arange(H * W).reshape(H, W), k, dims=(0, 1))
        if flip:
            grid = torch.flip(grid, dims=(1,))
        old_of_new = grid.reshape(-1)  # new position -> old cell
        new_of_old = torch.empty_like(old_of_new)
        new_of_old[old_of_new] = torch.arange(H * W)
        rec = batch["receiver"][:, old_of_new]  # old receiver of each new position
        out["receiver"] = torch.where(rec >= 0, new_of_old[rec.clamp(min=0)], rec)
    for key, v in batch.items():
        if key == "receiver":
            continue
        if v.ndim >= 3:  # (..., H, W)
            v = torch.rot90(v, k, dims=(-2, -1))
            if flip:
                v = torch.flip(v, dims=(-1,))
        out[key] = v
    return out


def select_targets(batch: dict, policy: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Targets and loss mask for a label policy.

    - ``observed`` (AfriFlood default): observed labels, unobserved windows masked out
    - ``naive``: unobserved treated as "no flood" (common practice)
    - ``oracle``: latent truth (synthetic upper bound, unavailable in reality)
    """
    pix = batch["pixel_mask"].unsqueeze(1)
    if policy == "observed":
        return batch["y_obs"], batch["m_obs"] * pix
    if policy == "naive":
        return batch["y_naive"], torch.ones_like(batch["y_naive"]) * pix
    if policy == "oracle":
        return batch["y_true"], torch.ones_like(batch["y_true"]) * pix
    raise ValueError(f"unknown label policy {policy!r}")


@dataclass
class TrainConfig:
    epochs: int = 8
    batch_size: int = 8
    lr: float = 2e-3
    weight_decay: float = 1e-4
    label_policy: str = "observed"
    patience: int = 3
    augment: bool = True
    num_threads: int = 8
    num_workers: int = 0
    device: str = "auto"  # "auto" -> cuda if available, else cpu
    seed: int = 0


class Trainer:
    def __init__(self, model: torch.nn.Module, cfg: TrainConfig) -> None:
        self.model = model
        self.cfg = cfg
        self.temperature = 1.0
        self.history: list[dict] = []
        dev = cfg.device
        if dev == "auto":
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(dev)
        self.model.to(self.device)

    def _to(self, batch: dict) -> dict:
        return {k: v.to(self.device, non_blocking=True) for k, v in batch.items()}

    def _loader(self, ds: FloodTileDataset, shuffle: bool) -> DataLoader:
        g = torch.Generator().manual_seed(self.cfg.seed)
        return DataLoader(
            ds,
            batch_size=self.cfg.batch_size,
            shuffle=shuffle,
            generator=g,
            num_workers=self.cfg.num_workers,
            pin_memory=self.device.type == "cuda",
            persistent_workers=self.cfg.num_workers > 0,
        )

    @torch.no_grad()
    def _val_loss(self, ds: FloodTileDataset) -> float:
        self.model.eval()
        tot, n = 0.0, 0.0
        for b in self._loader(ds, False):
            b = self._to(b)
            # model selection always uses observable labels (the oracle is unknowable)
            y, m = select_targets(b, "observed")
            z = self.model(b["x"], b.get("receiver"))
            tot += float(masked_bce(z, y, m)) * float(m.sum())
            n += float(m.sum())
        # no observed cell in the validation period (e.g. a radar gap): nothing to
        # select on, so the caller trains the configured epochs and keeps the last
        return tot / n if n else float("nan")

    def fit(self, train: FloodTileDataset, val: FloodTileDataset, log=print) -> Trainer:
        torch.manual_seed(self.cfg.seed)
        np.random.seed(self.cfg.seed)
        torch.set_num_threads(
            int(os.environ.get("SLURM_CPUS_PER_TASK", self.cfg.num_threads))
        )
        opt = torch.optim.AdamW(
            self.model.parameters(), lr=self.cfg.lr, weight_decay=self.cfg.weight_decay
        )
        steps = self.cfg.epochs * max(1, -(-len(train) // self.cfg.batch_size))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, self.cfg.lr, total_steps=steps)
        best, best_state, bad = float("inf"), None, 0
        for epoch in range(self.cfg.epochs):
            self.model.train()
            t0, tot, nb = time.time(), 0.0, 0
            aug_gen = torch.Generator().manual_seed(self.cfg.seed + 1000 * epoch)
            for b in self._loader(train, True):
                if self.cfg.augment:
                    b = d4_augment(b, aug_gen)
                b = self._to(b)
                y, m = select_targets(b, self.cfg.label_policy)
                loss = masked_bce(self.model(b["x"], b.get("receiver")), y, m)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                tot += float(loss.detach())
                nb += 1
            vl = self._val_loss(val)
            self.history.append({"epoch": epoch, "train_loss": tot / nb, "val_nll": vl})
            log(
                f"  epoch {epoch + 1}/{self.cfg.epochs} train={tot / nb:.4f} "
                f"val_nll={vl:.4f} ({time.time() - t0:.0f}s)"
            )
            if np.isnan(vl):  # empty validation: no early stopping
                continue
            if vl < best - 1e-5:
                best, best_state, bad = vl, copy.deepcopy(self.model.state_dict()), 0
            else:
                bad += 1
                if bad >= self.cfg.patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.calibrate(val)
        return self

    @torch.no_grad()
    def calibrate(self, val: FloodTileDataset) -> float:
        """Single temperature on validation *observed* labels (keeps monotonicity)."""
        self.model.eval()
        zs, ys = [], []
        for b in self._loader(val, False):
            b = self._to(b)
            y, m = select_targets(b, "observed")
            z = self.model(b["x"], b.get("receiver"))
            keep = m > 0
            zs.append(z[keep].cpu().numpy())
            ys.append(y[keep].cpu().numpy())
        if not zs or sum(z.size for z in zs) == 0:  # nothing observed: keep T = 1
            self.temperature = 1.0
            return self.temperature
        self.temperature = fit_temperature(np.concatenate(zs), np.concatenate(ys))
        return self.temperature

    @torch.no_grad()
    def predict_proba(
        self, x: np.ndarray | torch.Tensor, receiver: np.ndarray | None = None
    ) -> np.ndarray:
        self.model.eval()
        x = torch.as_tensor(x).to(self.device)
        squeeze = x.ndim == 3
        if squeeze:
            x = x[None]
        rec = None
        if receiver is not None:
            rec = torch.as_tensor(np.asarray(receiver, dtype=np.int64))
            rec = (rec[None] if rec.ndim == 1 else rec).to(self.device)
        p = torch.sigmoid(self.model(x, rec) / self.temperature).cpu().numpy()
        return p[0] if squeeze else p
