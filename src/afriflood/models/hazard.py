"""Observation-aware, multi-horizon flood hazard network (AfriFlood-Net).

Three design choices, each ablatable from the config:

1. **Modality gating** — every input group (past rain, forecast, static, ...) has
   its own encoder; past-rain features are gated by their availability mask and
   a learned "missing" embedding fills gaps. *Modality dropout* during training
   teaches robustness to whole-product outages.
2. **Discrete-time hazard head** — the network predicts daily conditional
   hazards :math:`\\lambda_d` for d = 1..7 and returns
   :math:`P(T \\le h) = 1 - \\prod_{d \\le h} (1 - \\lambda_d)`, so forecasts are
   monotone across lead times by construction (a 3-day probability can never be
   lower than the 1-day one).
3. **Observation-aware loss** (see :func:`masked_bce`) — unobserved cell-windows
   are excluded instead of being treated as negatives.

Defaults chosen for cross-region transfer (ablation 2026-11-29, AfriFlood-Synth
leave-region-out on cameroon_like, 3 seeds, oracle PR-AUC@3d 0.36 -> 0.44): the
day-of-year input is dropped (``drop_groups=("season",)``) because the network
memorised each training region's calendar instead of reading the rain, and
normalisation is per pixel (``norm="pixel"``) rather than tile-wide GroupNorm.
Pass ``norm="group", drop_groups=()`` for the previous behaviour.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from afriflood.datasets.cube import (
    HORIZONS,
    MAX_LEAD,
    MODALITIES,
    N_CHANNELS,
    channel_slices,
)


class PixelNorm(nn.Module):
    """LayerNorm over channels at each pixel (no statistics shared across the tile).

    GroupNorm normalises with the mean/variance of the whole tile, so a pixel's
    features depend on how wet or dry the *rest of the region* is that day; under
    a regional shift those statistics move and every pixel moves with them.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)


def _norm(kind: str, channels: int) -> nn.Module:
    if kind == "group":
        return nn.GroupNorm(8 if channels % 8 == 0 else 1, channels)
    if kind == "pixel":
        return PixelNorm(channels)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"unknown norm {kind!r}")


def _block(cin: int, cout: int, dropout: float, norm: str = "group") -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1),
        _norm(norm, cout),
        nn.GELU(),
        nn.Dropout2d(dropout),
        nn.Conv2d(cout, cout, 3, padding=1),
        _norm(norm, cout),
        nn.GELU(),
    )


class RiverRouting(nn.Module):
    """Hydrography-aware message passing along a drainage graph.

    Each cell aggregates the features of all cells upstream of it, with a learnt
    per-channel decay per hop: ``u = sum_k gamma^k A^k h`` where ``A`` moves
    features one cell downstream (D8 receiver). Returns the decay-weighted
    upstream *mean* of each channel plus log upstream mass, so the output scale
    does not explode with catchment size. Works on any graph given as a receiver
    index (e.g. HydroSHEDS flow directions); convolutions alone cannot tell which
    way water flows.
    """

    def __init__(self, channels: int, steps: int = 24) -> None:
        super().__init__()
        self.steps = steps
        self.gamma_logit = nn.Parameter(torch.linspace(0.0, 3.0, channels))

    def forward(self, h: torch.Tensor, receiver: torch.Tensor) -> torch.Tensor:
        B, C, H, W = h.shape
        N = H * W
        dev = h.device
        valid = receiver >= 0
        offs = (torch.arange(B, device=dev) * N)[:, None]
        src = (offs + torch.arange(N, device=dev)[None]).expand(B, N)[valid]
        dst = (offs + receiver.clamp(min=0))[valid]
        cur = h.permute(0, 2, 3, 1).reshape(B * N, C)
        cur_w = torch.ones_like(cur)
        gamma = torch.sigmoid(self.gamma_logit)
        acc = torch.zeros_like(cur)
        acc_w = torch.zeros_like(cur)
        for _ in range(self.steps):
            cur = gamma * torch.zeros_like(cur).index_add(0, dst, cur[src])
            cur_w = gamma * torch.zeros_like(cur_w).index_add(0, dst, cur_w[src])
            acc = acc + cur
            acc_w = acc_w + cur_w
        mean = acc / (acc_w + 1e-6)
        out = torch.cat([mean, torch.log1p(acc_w)], dim=1)
        return out.reshape(B, H, W, 2 * C).permute(0, 3, 1, 2)


class AfriFloodNet(nn.Module):
    def __init__(
        self,
        hidden: int = 32,
        dropout: float = 0.1,
        modality_dropout: float = 0.15,
        hazard_head: bool = True,
        gating: bool = True,
        local_skip: bool = True,
        routing: bool = True,
        routing_channels: int = 16,
        routing_steps: int = 24,
        prior_daily_rate: float = 0.01,
        norm: str = "pixel",
        drop_groups: tuple[str, ...] | list[str] = ("season",),
        history_channels: int = 0,
    ) -> None:
        """``history_channels`` > 0 adds a ``history`` input group read from the
        channels after the standard ``N_CHANNELS`` (e.g. per-cell last observed
        state and flood climatology); 0 keeps the published architecture."""
        super().__init__()
        self.slices = channel_slices()
        if history_channels:
            self.slices["history"] = slice(N_CHANNELS, N_CHANNELS + history_channels)
        self.modality_dropout = modality_dropout
        self.hazard_head = hazard_head
        self.gating = gating
        groups = {
            "rain_past": MODALITIES["rain_past"] + MODALITIES["rain_past_missing"],
            "rain_forecast": MODALITIES["rain_forecast"],
            "antecedent": MODALITIES["antecedent"],
            "static": MODALITIES["static"],
            "recent_obs": MODALITIES["recent_obs"],
            "season": MODALITIES["season"],
        }
        if history_channels:
            groups["history"] = history_channels
        unknown = set(drop_groups) - set(groups)
        if unknown:
            raise ValueError(f"unknown input groups {sorted(unknown)}")
        groups = {k: v for k, v in groups.items() if k not in drop_groups}
        self.group_names = list(groups)
        self.encoders = nn.ModuleDict(
            {name: nn.Conv2d(c, hidden, 1) for name, c in groups.items()}
        )
        self.missing_embed = nn.ParameterDict(
            {name: nn.Parameter(torch.zeros(1, hidden, 1, 1)) for name in groups}
        )
        self.enc1 = _block(hidden, hidden, dropout, norm)
        self.enc2 = _block(hidden, hidden * 2, dropout, norm)
        self.mid = _block(hidden * 2, hidden * 2, dropout, norm)
        self.dec1 = _block(hidden * 3, hidden, dropout, norm)
        out = MAX_LEAD if hazard_head else len(HORIZONS)
        self.local_skip = local_skip
        self.routing = (
            nn.ModuleDict(
                {
                    "pre": nn.Conv2d(hidden, routing_channels, 1),
                    "route": RiverRouting(routing_channels, routing_steps),
                    "post": nn.Conv2d(2 * routing_channels, hidden, 1),
                }
            )
            if routing
            else None
        )
        # Local (pixel-wise) path straight to the head: keeps pixel physics from
        # being overridden by memorised regional terrain context.
        self.local = (
            nn.Sequential(nn.Conv2d(hidden, hidden, 1), nn.GELU())
            if local_skip
            else None
        )
        self.head = nn.Conv2d(hidden * (2 if local_skip else 1), out, 1)
        # Start from a sensible prior instead of hazard 0.5/day (P(7d) ~ 0.99).
        p0 = prior_daily_rate if hazard_head else min(0.5, prior_daily_rate * 3)
        nn.init.zeros_(self.head.weight)
        nn.init.constant_(self.head.bias, float(torch.logit(torch.tensor(p0))))

    def _group_input(self, x: torch.Tensor, name: str) -> torch.Tensor:
        s = self.slices
        if name == "rain_past":
            return torch.cat([x[:, s["rain_past"]], x[:, s["rain_past_missing"]]], 1)
        return x[:, s[name]]

    def _availability(self, x: torch.Tensor, name: str) -> torch.Tensor:
        """Per-pixel availability in [0, 1] for each modality."""
        b, _, h, w = x.shape
        if name == "rain_past" and self.gating:
            return 1 - x[:, self.slices["rain_past_missing"]].mean(1, keepdim=True)
        return x.new_ones(b, 1, h, w)

    def fuse(self, x: torch.Tensor) -> torch.Tensor:
        z = 0
        for name in self.group_names:
            feat = self.encoders[name](self._group_input(x, name))
            avail = self._availability(x, name)
            if self.training and self.modality_dropout > 0 and name != "static":
                keep = (
                    torch.rand(x.shape[0], 1, 1, 1, device=x.device)
                    > self.modality_dropout
                )
                avail = avail * keep.float()
            z = z + avail * feat + (1 - avail) * self.missing_embed[name]
        return z

    def forward(
        self, x: torch.Tensor, receiver: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Per-horizon *logits* of P(flood within h days), ``(B, 3, H, W)``.

        ``receiver`` ``(B, H*W)``: drainage graph; when given (and routing is
        enabled) upstream information is propagated along it.
        """
        if x.ndim != 4:
            raise ValueError("inputs must have shape (batch, channel, height, width)")
        z = self.fuse(x)
        if self.routing is not None and receiver is not None:
            r = self.routing["route"](F.gelu(self.routing["pre"](z)), receiver)
            z = z + self.routing["post"](r)
        e1 = self.enc1(z)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        m = self.mid(e2)
        up = F.interpolate(m, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d = self.dec1(torch.cat([up, e1], 1))
        if self.local is not None:
            d = torch.cat([d, self.local(z)], 1)
        out = self.head(d)
        if not self.hazard_head:
            return out
        # discrete-time hazard: log S(h) = sum_{d<=h} log(1 - lambda_d)
        log_surv = torch.cumsum(F.logsigmoid(-out), dim=1)  # log(1 - sigmoid(o))
        idx = torch.tensor([h - 1 for h in HORIZONS], device=x.device)
        log_s = log_surv.index_select(1, idx).clamp(max=-1e-6)
        # logit(1 - S) = log(1 - S) - log S
        return torch.log(-torch.expm1(log_s)) - log_s


def masked_bce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    """Binary cross-entropy averaged over ``mask`` > 0 elements only."""
    loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    denom = mask.sum().clamp(min=1.0)
    return (loss * mask).sum() / denom
