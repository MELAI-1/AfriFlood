"""Reference forecasters sharing a single ``fit(train) / predict(sample)`` interface.

All baselines see exactly the same issue-time information as neural models and
are fitted on the same observation-aware labels unless stated otherwise.
"""

from __future__ import annotations

import numpy as np

from afriflood.datasets.cube import HORIZONS, FloodCube, build_inputs, channel_slices

K = len(HORIZONS)


def _labels(item: dict, policy: str) -> tuple[np.ndarray, np.ndarray]:
    if policy == "oracle":
        y = item["y_true"]
        return y, np.ones_like(y)
    if policy == "naive":
        y = item["y_naive"]
        return y, np.ones_like(y)
    return item["y_obs"], item["m_obs"]


class Climatology:
    """P(event within h | calendar month), pooled over training regions."""

    name = "climatology"

    def fit(self, cube: FloodCube, dataset, policy: str = "observed") -> Climatology:
        num = np.zeros((12, K))
        den = np.zeros((12, K))
        for i in range(len(dataset)):
            region, day = dataset.index[i]
            from afriflood.datasets.cube import window_labels

            lab = window_labels(cube, region, day)
            y, m = _labels(lab, policy)
            mon = self._month(cube, day)
            pm = dataset.pixel_masks.get(region)
            w = m if pm is None else m * pm
            num[mon] += (y * w).sum((1, 2))
            den[mon] += w.sum((1, 2))
        prior = num.sum(0) / np.maximum(den.sum(0), 1)
        self.table = np.where(den > 0, (num + 5 * prior) / (den + 5), prior)
        return self

    @staticmethod
    def _month(cube: FloodCube, day: int) -> int:
        return int(((cube.start_doy + day) % 365) / 30.42) % 12

    def predict(self, cube: FloodCube, region: int, day: int) -> np.ndarray:
        H, W = cube.shape
        return np.broadcast_to(
            self.table[self._month(cube, day)][:, None, None], (K, H, W)
        )


class Persistence:
    """Recent observed flood -> conditional event frequency learnt on training data."""

    name = "persistence"

    def fit(self, cube: FloodCube, dataset, policy: str = "observed") -> Persistence:
        from afriflood.datasets.cube import window_labels

        s = channel_slices()["recent_obs"]
        num = np.zeros((2, K))
        den = np.zeros((2, K))
        for region, day in dataset.index:
            x = build_inputs(cube, region, day)[s][0] > 0.5
            y, m = _labels(window_labels(cube, region, day), policy)
            for state in (0, 1):
                sel = (x == state) * m
                num[state] += (y * sel).sum((1, 2))
                den[state] += sel.sum((1, 2))
        self.table = num / np.maximum(den, 1)
        return self

    def predict(self, cube: FloodCube, region: int, day: int) -> np.ndarray:
        s = channel_slices()["recent_obs"]
        x = (build_inputs(cube, region, day)[s][0] > 0.5).astype(int)
        return np.moveaxis(self.table[x], -1, 0)


class PixelModel:
    """Tabular per-pixel model (logistic regression or gradient boosting).

    Features: all input channels at the pixel plus a 5x5 neighbourhood mean of
    rainfall/forecast channels. Missing rainfall stays NaN for gradient boosting
    (native missing-value handling) and is zero-filled with indicators for logistic.
    """

    def __init__(self, kind: str = "hgb", max_samples: int = 300_000, seed: int = 0):
        self.kind = kind
        self.name = {"hgb": "gbdt", "logreg": "logistic"}[kind]
        self.max_samples = max_samples
        self.seed = seed

    @staticmethod
    def features(cube: FloodCube, region: int, day: int) -> np.ndarray:
        from scipy.ndimage import uniform_filter

        x = build_inputs(cube, region, day)
        s = channel_slices()
        ctx = uniform_filter(
            np.concatenate([x[s["rain_past"]][-3:], x[s["rain_forecast"]]]),
            size=(1, 5, 5),
        )
        feats = np.concatenate([x, ctx])
        return feats.reshape(feats.shape[0], -1).T  # (H*W, F)

    def fit(self, cube: FloodCube, dataset, policy: str = "observed") -> PixelModel:
        from afriflood.datasets.cube import window_labels

        rng = np.random.default_rng(self.seed)
        per_sample = max(1, self.max_samples // max(len(dataset), 1))
        Xs, Ys, Ms = [], [], []
        for region, day in dataset.index:
            f = self.features(cube, region, day)
            y, m = _labels(window_labels(cube, region, day), policy)
            y, m = y.reshape(K, -1).T, m.reshape(K, -1).T
            pm = dataset.pixel_masks.get(region)
            cand = np.arange(f.shape[0]) if pm is None else np.flatnonzero(pm.ravel())
            pick = rng.choice(cand, min(per_sample, cand.size), replace=False)
            Xs.append(f[pick])
            Ys.append(y[pick])
            Ms.append(m[pick])
        X, Y, M = np.concatenate(Xs), np.concatenate(Ys), np.concatenate(Ms)
        self.models = []
        for k in range(K):
            sel = M[:, k] > 0
            self.models.append(self._make().fit(X[sel], Y[sel, k]))
        return self

    def _make(self):
        if self.kind == "hgb":
            from sklearn.ensemble import HistGradientBoostingClassifier

            return HistGradientBoostingClassifier(
                max_iter=200,
                learning_rate=0.08,
                max_leaf_nodes=31,
                random_state=self.seed,
            )
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=1.0))

    def predict(self, cube: FloodCube, region: int, day: int) -> np.ndarray:
        H, W = cube.shape
        f = self.features(cube, region, day)
        out = np.stack([m.predict_proba(f)[:, 1] for m in self.models])
        return out.reshape(K, H, W)
