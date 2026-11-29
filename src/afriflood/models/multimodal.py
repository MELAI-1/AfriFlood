"""Minimal multi-horizon pixel-wise risk model for research prototyping."""

from __future__ import annotations

import torch
from torch import nn


class MultiHorizonRiskNet(nn.Module):
    """Predict per-pixel flood logits for each configured forecast horizon.

    Input channels should include explicit missingness indicators. This compact
    network is a code skeleton, not a claim that a CNN is the proposed final model.
    """

    def __init__(
        self,
        input_channels: int,
        horizons: int = 3,
        hidden_channels: int = 32,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if input_channels < 1 or horizons < 1 or hidden_channels < 1:
            raise ValueError("channel and horizon counts must be positive")
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, hidden_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.GELU(),
            nn.Dropout2d(dropout),
            nn.Conv2d(hidden_channels, hidden_channels, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.head = nn.Conv2d(hidden_channels, horizons, kernel_size=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return logits shaped ``(batch, horizon, height, width)``."""
        if inputs.ndim != 4:
            raise ValueError("inputs must have shape (batch, channel, height, width)")
        return self.head(self.encoder(inputs))
