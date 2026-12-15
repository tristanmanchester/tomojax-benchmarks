"""Analytic ellipses, Poisson counts, fixed-pattern gain, spoiled flats and view-dependent shadows.

stress.py TAG opposite|joint|sweep. PYTHONPATH selects the unmodified or patched source.
"""

from dataclasses import replace
import json
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d

import tomojax as tj

CASES = [
    ("clean", -7.25, 19),
    ("clean", 145.5, 71),
    ("rings", 53.75, 129),
    ("rings", -120.25, 17),
    ("streaks", -80.5, 29),
    ("streaks", 130.25, 81),
    ("bad-flat", 65.5, 101),
    ("bad-flat", -147.25, 99),
    ("combined", 8.5, 107),
    ("combined", 50.5, 109),
    ("combined", -107.25, 119),
    ("combined", 150.0, 137),
]


def make(kind, c, seed):
    rng = np.random.default_rng(seed)
    n, rows, nviews = 512, 8, 181
    angles = np.linspace(-31, 149, nviews)
    theta = np.deg2rad(angles)
    u = np.arange(n) - (n - 1) / 2 + c
    signal = np.zeros((nviews, n))
    for j in range(20):
        x, y = rng.uniform(-62, 62, 2)
        rx, ry = rng.uniform(3, 15, 2)
        if j == 0:
            x, y, rx, ry = 0, 0, 85, 77
        alpha = rng.uniform(0, np.pi)
        radius = np.hypot(rx * np.cos(theta - alpha), ry * np.sin(theta - alpha))
        v = (u[None, :] - (x * np.cos(theta) - y * np.sin(theta))[:, None]) / radius[:, None]
        signal += (
            rng.uniform(0.002, 0.006)
            * 2
            * rx
            * ry
            / radius[:, None]
            * np.sqrt(np.maximum(0, 1 - v * v))
        )
    signal = gaussian_filter1d(signal, 0.85, axis=-1)
    if kind == "combined":
        signal *= 0.18
    if kind == "bad-flat":
        signal *= 0.35
    obs = np.broadcast_to(signal[:, None, :], (nviews, rows, n)).copy()
    if kind != "clean":
        obs = -np.log(np.maximum(1, rng.poisson(12000 * np.exp(-obs))) / 12000)
    if kind in ("rings", "combined"):
        # Persistent gain errors at random detector columns, visible as rings in FBP.
        pattern = rng.normal(0, 0.022, (1, 1, n))
        idx = rng.choice(n, 12, replace=False)
        pattern[:, :, idx] += rng.normal(0, 0.17, len(idx))
        obs += pattern
    if kind in ("bad-flat", "combined"):
        # A foreign object's shadow in one flat exposure changes sign after the log.
        # Interpolating to the other flat spreads the error through the acquisition.
        xx = np.arange(n)
        damaged = np.zeros(n)
        for _ in range(6):
            mu = rng.uniform(0, n)
            sigma = rng.uniform(2, 35)
            damaged += rng.uniform(0.10, 0.32) * np.exp(-0.5 * ((xx - mu) / sigma) ** 2)
        t = np.linspace(0, 1, nviews)[:, None, None]
        obs += np.log(1 - t + t * np.exp(-damaged))
    if kind in ("streaks", "combined"):
        # Short beam interruptions at distinct angles add a spatially varying error.
        for start in rng.choice(nviews - 5, 4, replace=False):
            shadow = 0.25 * np.exp(
                -0.5 * ((np.arange(n) - rng.uniform(0, n)) / rng.uniform(12, 60)) ** 2
            )
            obs[start : start + 4] += shadow
    d = tj.Detector(n, rows, 0.54, 0.54)
    grid = tj.Grid(n, n, rows, 0.54, 0.54, 0.54)
    return tj.Scan(obs.astype(np.float32), tj.ParallelGeometry(grid, d, angles))


def sweep(scan):
    thin = scan.cropped(slice(3, 5), slice(None)).selected(slice(None, None, 4))
    n = thin.grid.nx
    u = np.arange(n) - n / 2
    inside = u[:, None] ** 2 + u**2 < (0.45 * n) ** 2

    def score(c):
        d = replace(thin.detector, center=(float(c) * thin.detector.du, thin.detector.center[1]))
        realigned = replace(thin, geometry=replace(thin.geometry, detector=d))
        vol = np.asarray(tj.reconstruct(realigned, "fbp").volume)
        im = vol[vol.shape[0] // 2]
        return -np.minimum(im[inside], 0).sum()

    # Cover both signs, independent of all estimates. The admissible interval
    # keeps the simulated specimen in view (maximum radius 105 px).
    coarse = np.arange(-152, 153, 4)
    best = coarse[np.argmin([score(v) for v in coarse])]
    fine = np.arange(max(-152, best - 4), min(152, best + 4) + 0.01, 0.25)
    return float(fine[np.argmin([score(v) for v in fine])])


if __name__ == "__main__":
    tag, method = sys.argv[1:3]
    data = []
    cases = CASES
    if "--holdout" in sys.argv:
        rng = np.random.default_rng(2027)
        cases = [("combined", rng.uniform(-150, 150), int(rng.integers(2**31))) for _ in range(80)]
    for kind, c, seed in cases:
        scan = make(kind, c, seed)
        if method == "sweep":
            fitted = sweep(scan)
        else:
            result = tj.align(
                scan,
                fit="center",
                method={"opposite": "opposite-views", "joint": "joint", "default": None}[method],
            )
            fitted = result.info["calibration"]["center"]["change"]
        rec = dict(kind=kind, truth=c, seed=seed, estimate=fitted, error=fitted - c)
        data.append(rec)
        print(rec, flush=True)
        Path(f"stress-{tag}-{method}.json").write_text(json.dumps(data, indent=1))
