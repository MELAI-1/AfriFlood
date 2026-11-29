"""Small calibration utilities; fit parameters on validation data only."""

from __future__ import annotations

import numpy as np


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Convert binary logits to probabilities using a positive temperature."""
    values = np.asarray(logits, dtype=np.float64)
    if temperature <= 0:
        raise ValueError("temperature must be greater than zero")
    scaled = values / temperature
    return 1.0 / (1.0 + np.exp(-np.clip(scaled, -700.0, 700.0)))


def expected_calibration_error(
    probabilities: np.ndarray,
    labels: np.ndarray,
    bins: int = 10,
) -> float:
    """Compute equal-width binary ECE; empty bins contribute zero."""
    probs = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    targets = np.asarray(labels, dtype=np.float64).reshape(-1)
    if probs.shape != targets.shape:
        raise ValueError("probabilities and labels must have the same shape")
    if probs.size == 0:
        raise ValueError("at least one prediction is required")
    if bins < 1:
        raise ValueError("bins must be at least one")
    if np.any((probs < 0) | (probs > 1)):
        raise ValueError("probabilities must lie in [0, 1]")
    if np.any((targets != 0) & (targets != 1)):
        raise ValueError("labels must be binary")

    edges = np.linspace(0.0, 1.0, bins + 1)
    ece = 0.0
    for index in range(bins):
        in_bin = (probs >= edges[index]) & (
            probs <= edges[index + 1] if index == bins - 1 else probs < edges[index + 1]
        )
        if np.any(in_bin):
            ece += in_bin.mean() * abs(probs[in_bin].mean() - targets[in_bin].mean())
    return float(ece)


def logit(probabilities: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.clip(np.asarray(probabilities, dtype=np.float64), eps, 1 - eps)
    return np.log(p) - np.log1p(-p)


def fit_temperature(
    logits: np.ndarray,
    labels: np.ndarray,
    bounds: tuple[float, float] = (0.05, 20.0),
    iters: int = 60,
) -> float:
    """Fit a temperature minimising validation NLL (golden-section on log T)."""
    z = np.asarray(logits, dtype=np.float64).ravel()
    y = np.asarray(labels, dtype=np.float64).ravel()
    if z.shape != y.shape or z.size == 0:
        raise ValueError("logits and labels must be non-empty and the same shape")

    def nll(log_t: float) -> float:
        s = z / np.exp(log_t)
        # numerically stable BCE with logits
        return float(np.mean(np.maximum(s, 0) - s * y + np.log1p(np.exp(-np.abs(s)))))

    a, b = np.log(bounds[0]), np.log(bounds[1])
    g = (np.sqrt(5) - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = nll(c), nll(d)
    for _ in range(iters):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = nll(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = nll(d)
    return float(np.exp((a + b) / 2))


def enforce_monotone_horizons(probabilities: np.ndarray, axis: int = 0) -> np.ndarray:
    """P(event within h) must be non-decreasing in h; apply a running maximum."""
    return np.maximum.accumulate(np.asarray(probabilities), axis=axis)
