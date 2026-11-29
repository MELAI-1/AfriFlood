"""Datasets: the FloodCube container, the tile dataset, and AfriFlood-Synth."""

from afriflood.datasets.cube import (
    HORIZONS,
    MODALITIES,
    N_CHANNELS,
    FloodCube,
    FloodTileDataset,
    build_inputs,
    window_labels,
)
from afriflood.datasets.synthetic import (
    ARCHETYPES,
    ClimateArchetype,
    describe,
    make_synthetic_cube,
)

__all__ = [
    "ARCHETYPES",
    "HORIZONS",
    "MODALITIES",
    "N_CHANNELS",
    "ClimateArchetype",
    "FloodCube",
    "FloodTileDataset",
    "build_inputs",
    "describe",
    "make_synthetic_cube",
    "window_labels",
]
