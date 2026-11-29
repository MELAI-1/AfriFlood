"""AfriFlood: observation-aware, transferable flood forecasting for data-sparse regions.

>>> import afriflood as af
>>> cube = af.datasets.make_synthetic_cube(n_days=400, size=32)
>>> split = af.splits.make_split(cube, "lro", test_regions=["cameroon_like"])
>>> model = af.models.AfriFloodNet()
"""

__version__ = "0.3.0"

from afriflood import (  # noqa: E402
    baselines,
    calibration,
    datasets,
    metrics,
    models,
    splits,
    training,
    viz,
)

__all__ = [
    "baselines",
    "calibration",
    "datasets",
    "metrics",
    "models",
    "splits",
    "training",
    "viz",
    "__version__",
]
