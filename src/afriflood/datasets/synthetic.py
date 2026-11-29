"""AfriFlood-Synth: a procedurally generated, hydrologically motivated benchmark.

Why a synthetic benchmark? Real African flood labels are sparse and, crucially,
*observation-biased*: optical satellites miss floods under the same clouds that
bring the rain. With real data the latent truth is never available, so the bias
introduced by naive labelling ("unobserved = dry") cannot be measured. Here the
latent flood state is known, so we can quantify:

1. how much naive labels distort skill and calibration estimates,
2. whether observation-aware training recovers the oracle model,
3. how methods degrade under region shift and missing predictors.

Results on AfriFlood-Synth validate the *protocol and pipeline*; they are not
evidence about real-world forecast skill and must never be reported as such.

The generator is deliberately simple and fully seeded:

- terrain: correlated random field + regional slope -> topographic wetness index;
- rainfall: seasonal regime per climate archetype, spatially correlated storms;
- hydrology (v2): soil bucket -> runoff -> D8 channel routing over several days
  -> overbank flooding above a bankfull capacity growing with upstream area
  (v1, ``hydrology='local'``): leaky soil bucket -> runoff -> lagged, spatially
  smoothed routing (a discharge proxy) -> flood probability via wetness index;
- observations: satellite revisit x cloud cover, where cloud correlates with
  rain (missing-not-at-random labels);
- rainfall product: multiplicative error + region-specific missing days/patches;
- rainfall forecast: true future accumulation with lead-dependent error.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.ndimage import gaussian_filter

from afriflood.datasets.cube import HORIZONS, FloodCube


@dataclass(frozen=True)
class ClimateArchetype:
    """Parameters of one synthetic region (not a real place)."""

    name: str
    mean_rain: float  # mm/day annual mean
    seasonality: float  # 0 = uniform, 1 = strongly seasonal
    peak_doy: int  # day of year of wet-season peak
    bimodal: bool  # two rainy seasons (equatorial)
    storminess: float  # share of rain from intense storms
    relief: float  # terrain amplitude
    impervious: float  # mean imperviousness (urbanisation)
    cloud_rainy: float  # P(cloud | rain)
    revisit_days: int  # satellite revisit
    rain_missing: float  # share of missing rainfall-product days
    flood_threshold: float  # regional resilience (higher = fewer floods)


ARCHETYPES: tuple[ClimateArchetype, ...] = (
    ClimateArchetype(
        "sahel", 1.6, 0.95, 220, False, 0.7, 0.4, 0.10, 0.55, 2, 0.05, 2.0
    ),
    ClimateArchetype(
        "sudanian", 2.8, 0.8, 225, False, 0.6, 0.6, 0.12, 0.65, 2, 0.05, 2.2
    ),
    ClimateArchetype(
        "guinean_coast", 5.0, 0.6, 180, True, 0.5, 0.5, 0.30, 0.80, 2, 0.08, 2.6
    ),
    ClimateArchetype(
        "equatorial", 5.5, 0.35, 105, True, 0.45, 0.7, 0.08, 0.85, 3, 0.10, 2.8
    ),
    ClimateArchetype(
        "highlands", 3.5, 0.7, 210, False, 0.55, 1.4, 0.10, 0.70, 2, 0.08, 2.4
    ),
    # Held-out, data-poor archetype mixing coastal-equatorial and Sudanian traits
    # (Cameroon spans these climates). More missing rainfall, cloudier, sparser revisit.
    ClimateArchetype(
        "cameroon_like", 4.2, 0.6, 200, True, 0.55, 0.9, 0.18, 0.85, 3, 0.30, 2.5
    ),
)


def _field(
    rng: np.random.Generator, shape: tuple[int, int], sigma: float
) -> np.ndarray:
    f = gaussian_filter(rng.standard_normal(shape), sigma, mode="wrap")
    return (f - f.mean()) / (f.std() + 1e-8)


def _seasonal_rate(arch: ClimateArchetype, doy: np.ndarray) -> np.ndarray:
    phase = 2 * np.pi * (doy - arch.peak_doy) / 365.0
    if arch.bimodal:
        shape = 0.5 * (1 + np.cos(2 * phase))
    else:
        shape = 0.5 * (1 + np.cos(phase))
    shape = shape**2
    seasonal = (1 - arch.seasonality) + arch.seasonality * shape / max(
        shape.mean(), 1e-6
    )
    return arch.mean_rain * seasonal


def generate_region(
    arch: ClimateArchetype,
    n_days: int,
    size: int,
    rng: np.random.Generator,
    start_doy: int = 1,
    hydrology: str = "routed",
) -> dict[str, np.ndarray]:
    H = W = size
    # --- terrain ---------------------------------------------------------------
    elev = arch.relief * _field(rng, (H, W), 6) + 0.6 * np.linspace(-1, 1, W)[None, :]
    local = elev - gaussian_filter(elev, 8, mode="nearest")
    valley = -local / (local.std() + 1e-8)  # >0 in valleys
    upstream = gaussian_filter(np.maximum(valley, 0), 3) + 0.3 * (
        -elev - (-elev).mean()
    ) / (elev.std() + 1e-8)
    wetness = (upstream - upstream.mean()) / (upstream.std() + 1e-8)
    impervious = np.clip(
        arch.impervious
        + 0.15 * _field(rng, (H, W), 4)
        + 0.2 * (_field(rng, (H, W), 2) > 1.8),
        0,
        1,
    )

    # --- rainfall --------------------------------------------------------------
    doy = (start_doy + np.arange(n_days)) % 365
    rate = _seasonal_rate(arch, doy)
    rain = np.zeros((n_days, H, W), np.float32)
    for t in range(n_days):
        wet_prob = np.clip(rate[t] / (arch.mean_rain * 2.2), 0.02, 0.95)
        if rng.random() < wet_prob:
            # stratiform background
            bg = np.exp(0.6 * _field(rng, (H, W), 10)) * rate[t] * (1 - arch.storminess)
            # convective storms
            storm = np.zeros((H, W))
            for _ in range(rng.poisson(1 + 2 * wet_prob)):
                cy, cx = rng.integers(0, H), rng.integers(0, W)
                rad = rng.uniform(3, 9)
                yy, xx = np.ogrid[:H, :W]
                amp = rng.gamma(2.0, rate[t] * arch.storminess * 4)
                storm += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * rad**2))
            rain[t] = bg + storm
    rain = rain.astype(np.float32)

    # --- hydrology -------------------------------------------------------------
    flood, p_flood = (_hydrology_routed if hydrology == "routed" else _hydrology_local)(
        arch, rain, elev, wetness, impervious, rng
    )
    receiver, _ = d8_routing(elev)
    receiver = np.where(receiver == np.arange(size * size), -1, receiver).astype(
        np.int32
    )

    # --- label observations (MNAR: clouds come with rain) -----------------------
    pass_day = (
        np.arange(n_days) + rng.integers(0, arch.revisit_days)
    ) % arch.revisit_days == 0
    raining = gaussian_filter(rain, (0, 3, 3)) > 1.0
    cloud_p = np.where(raining, arch.cloud_rainy, 0.15)
    clouds = rng.random((n_days, H, W)) < cloud_p
    obs_mask = pass_day[:, None, None] & ~clouds

    # --- rainfall product (inputs) -------------------------------------------
    rain_obs = (rain * np.exp(0.35 * rng.standard_normal(rain.shape) - 0.06)).astype(
        np.float32
    )
    missing_day = rng.random(n_days) < arch.rain_missing
    rain_obs[missing_day] = np.nan
    patch = rng.random(n_days) < arch.rain_missing / 2
    for t in np.where(patch)[0]:
        y0, x0 = rng.integers(0, H // 2), rng.integers(0, W // 2)
        rain_obs[t, y0 : y0 + H // 2, x0 : x0 + W // 2] = np.nan

    # --- rainfall forecast at issue time: accumulations over 1/3/7 days -------
    csum = np.concatenate([np.zeros((1, H, W)), np.cumsum(rain, 0)], 0)
    fcst = np.zeros((n_days, len(HORIZONS), H, W), np.float32)
    for i, h in enumerate(HORIZONS):
        end = np.minimum(np.arange(n_days) + 1 + h, n_days)
        acc = csum[end] - csum[np.arange(n_days) + 1].clip(max=n_days)
        sigma = 0.25 + 0.1 * h
        noise = np.exp(sigma * _smooth_noise(rng, acc.shape) - sigma**2 / 2)
        fcst[:, i] = acc * noise

    if hydrology == "routed":
        # what HydroSHEDS-style flow accumulation would provide
        _, area = d8_routing(elev)
        drain = np.log(area)
        drain = (drain - drain.mean()) / (drain.std() + 1e-8)
    else:
        drain = wetness
    static = np.stack(
        [
            (elev - elev.mean()) / (elev.std() + 1e-8),
            drain,
            (impervious - 0.15) / 0.15,
        ]
    ).astype(np.float32)
    return {
        "rain_obs": rain_obs,
        "rain_fcst": fcst,
        "static": static,
        "flood": flood,
        "obs_mask": obs_mask,
        "p_flood": p_flood,
        "receiver": receiver,
    }


# ----------------------------------------------------------------------------- hydrology
_D8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def d8_routing(elev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Steepest-descent receiver of every cell (flat index; -1 = leaves the domain).

    Border cells drain out of the domain when no lower neighbour exists, interior
    pits keep their water (lakes / swamps, emptied by losses).
    Returns ``(receiver, upstream_area)``; upstream area counts contributing cells.
    """
    H, W = elev.shape
    receiver = np.arange(H * W)
    for i in range(H):
        for j in range(W):
            best, drop = None, 0.0
            for di, dj in _D8:
                ii, jj = i + di, j + dj
                if 0 <= ii < H and 0 <= jj < W:
                    d = (elev[i, j] - elev[ii, jj]) / np.hypot(di, dj)
                    if d > drop:
                        best, drop = ii * W + jj, d
            if best is not None:
                receiver[i * W + j] = best
            elif i in (0, H - 1) or j in (0, W - 1):
                receiver[i * W + j] = -1
    area = np.ones(H * W)
    for c in np.argsort(-elev.ravel()):  # high to low: donors before receivers
        r = receiver[c]
        if r >= 0 and r != c:
            area[r] += area[c]
    return receiver, area.reshape(H, W)


def _hydrology_routed(arch, rain, elev, wetness, impervious, rng):
    """Soil bucket -> runoff -> D8 channel routing (several sub-steps per day so a
    rain pulse travels ~3 cells/day) -> overbank flooding when storage exceeds a
    bankfull capacity that grows with upstream area. Floods therefore depend on
    rain far upstream and days earlier: a non-local, lagged, threshold process."""
    n_days, H, W = rain.shape
    receiver, area = d8_routing(elev)
    has_rx = (receiver >= 0) & (receiver != np.arange(H * W))
    src, dst = np.flatnonzero(has_rx), receiver[has_rx]
    bankfull = 3.0 * area.ravel() ** 0.7 + 30.0
    soil = np.zeros(H * W)
    store = np.zeros(H * W)
    perv = (1 - impervious).ravel()
    imp = impervious.ravel()
    capacity = 60.0
    flood = np.zeros((n_days, H, W), np.uint8)
    p_flood = np.zeros((n_days, H, W), np.float32)
    prev = np.zeros(H * W, bool)
    for t in range(n_days):
        r = rain[t].ravel().astype(np.float64)
        soil = 0.93 * soil + r * perv
        excess = np.maximum(soil - capacity, 0)
        soil = np.minimum(soil, capacity)
        store = 0.9 * store + excess + 0.8 * r * imp
        for _ in range(3):
            out = 0.6 * store
            store = store - out
            np.add.at(store, dst, out[src])
        level = np.log(store + 1.0) - np.log(bankfull)
        logit = (
            4.0 * level
            + 0.6 * imp * np.log1p(r)
            + 0.5 * wetness.ravel()
            - 1.5 * arch.flood_threshold
            - 0.5
        )
        p = 1 / (1 + np.exp(-logit))
        cur = (rng.random(H * W) < p) | (prev & (rng.random(H * W) < 0.5))
        flood[t] = cur.reshape(H, W)
        p_flood[t] = p.reshape(H, W)
        prev = cur
    return flood, p_flood


def _hydrology_local(arch, rain, elev, wetness, impervious, rng):
    """v1 generator: local, spatially smoothed discharge proxy (easier benchmark)."""
    n_days, H, W = rain.shape
    soil = np.zeros((H, W))
    discharge = np.zeros((H, W))
    capacity = 60.0
    flood = np.zeros((n_days, H, W), np.uint8)
    p_flood = np.zeros((n_days, H, W), np.float32)
    for t in range(n_days):
        soil = 0.93 * soil + rain[t] * (1 - impervious)
        excess = np.maximum(soil - capacity, 0)
        soil = np.minimum(soil, capacity)
        runoff = excess + rain[t] * impervious
        routed = gaussian_filter(runoff, 4, mode="nearest") * (
            1 + 0.8 * np.maximum(wetness, 0)
        )
        discharge = 0.75 * discharge + routed
        logit = (
            1.3 * np.log1p(discharge) * (1 + 0.6 * wetness)
            + 0.5 * impervious * np.log1p(rain[t])
            - 3.0 * arch.flood_threshold
            - 2.2
        )
        p = 1 / (1 + np.exp(-logit))
        p_flood[t] = p
        new = rng.random((H, W)) < p
        persist = (flood[t - 1] == 1) & (rng.random((H, W)) < 0.55) if t else False
        flood[t] = new | persist
    return flood, p_flood


def _smooth_noise(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    n = rng.standard_normal(shape)
    n = gaussian_filter(n, (0, 4, 4))
    return n / (n.std() + 1e-8)


def make_synthetic_cube(
    n_days: int = 730,
    size: int = 48,
    seed: int = 2026,
    archetypes: tuple[ClimateArchetype, ...] = ARCHETYPES,
    flood_threshold_scale: float = 1.0,
    hydrology: str = "routed",
    terrain_replicates: int = 1,
    held_out: tuple[str, ...] = ("cameroon_like",),
) -> FloodCube:
    """Generate AfriFlood-Synth. Deterministic for a given set of arguments.

    ``hydrology``: ``"routed"`` (v2, D8 channel routing; default) or ``"local"`` (v1).
    ``terrain_replicates``: independent terrains per *training* archetype (more
    spatial diversity); held-out archetypes are never replicated, so a
    leave-region-out test cannot see a sibling terrain of its own climate.
    """
    if hydrology not in {"routed", "local"}:
        raise ValueError("hydrology must be 'routed' or 'local'")
    parts, names = [], []
    for i, arch in enumerate(archetypes):
        reps = 1 if arch.name in held_out else terrain_replicates
        for k in range(reps):
            rng = np.random.default_rng([seed, i, k] if k else [seed, i])
            a = replace(
                arch, flood_threshold=arch.flood_threshold * flood_threshold_scale
            )
            parts.append(generate_region(a, n_days, size, rng, hydrology=hydrology))
            names.append(arch.name if k == 0 else f"{arch.name}_r{k}")
    stack = {
        k: np.stack([p[k] for p in parts])
        for k in parts[0]
        if k not in ("p_flood", "receiver")
    }
    return FloodCube(
        region_names=names,
        has_oracle=True,
        meta={
            "generator": f"afriflood-synth-{'v2' if hydrology == 'routed' else 'v1'}",
            "seed": seed,
            "size": size,
            "days": n_days,
            "terrain_replicates": terrain_replicates,
        },
        receiver=np.stack([p["receiver"] for p in parts]),
        **stack,
    )


def describe(cube: FloodCube) -> dict[str, dict[str, float]]:
    """Per-region summary statistics (base rates, observation and missing rates)."""
    out = {}
    for r, name in enumerate(cube.region_names):
        f, o = cube.flood[r], cube.obs_mask[r]
        out[name] = {
            "flood_rate": float(f.mean()),
            "obs_rate": float(o.mean()),
            "obs_rate_when_flooded": (
                float(o[f == 1].mean()) if f.any() else float("nan")
            ),
            "rain_missing": float(np.isnan(cube.rain_obs[r]).mean()),
            "mean_rain": float(np.nanmean(cube.rain_obs[r])),
        }
    return out
