"""Analytic ellipsoid scenes: exact line integrals along any rays, and supersampled voxel truth.

Coordinates are physical and follow ASTRA's 3-D convention: volume arrays are (z, y, x),
x along the last axis, every coordinate increasing with its index. Rays come from ASTRA
``cone_vec`` or ``parallel3d_vec`` rows, so the data never pass through any library's
projector. Everything runs on the GPU with CuPy in float64.
"""

from __future__ import annotations

import cupy as cp
import numpy as np


def rotation(z_deg: float, x_deg: float = 0.0) -> np.ndarray:
    cz, sz = np.cos(np.deg2rad(z_deg)), np.sin(np.deg2rad(z_deg))
    cx, sx = np.cos(np.deg2rad(x_deg)), np.sin(np.deg2rad(x_deg))
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1.0]])
    rx = np.array([[1.0, 0, 0], [0, cx, -sx], [0, sx, cx]])
    return rz @ rx


def scene(kind: str, extent: np.ndarray, seed: int = 7) -> list[tuple]:
    """Ellipsoids (density per unit length, centre xyz, semi-axes xyz, rotation) for a scene.

    ``extent`` is the half-width of the object box (x, y, z). ``cone`` fills a cylinder of
    radius 0.84 x-half-width and height 0.80 z-half-width; ``plate`` is a flat disk for
    laminography. Both carry nested structure, low-contrast inserts and a field of small
    beads from 1.5 to 6 voxels across. Densities are relative; callers rescale the data.
    """
    rng = np.random.default_rng(seed)
    ex, ey, ez = extent
    out = []
    if kind == "cone":
        r, h = 0.84 * ex, 0.80 * ez
        out += [
            (1.0, (0, 0, 0), (r, 0.96 * r, h), rotation(0)),
            (-0.35, (0.05 * ex, -0.04 * ey, 0.02 * ez), (0.78 * r, 0.70 * r, 0.86 * h), rotation(17)),
            (0.6, (-0.30 * ex, 0.12 * ey, 0.25 * ez), (0.18 * ex, 0.26 * ey, 0.30 * ez), rotation(25, 10)),
            (-0.4, (0.28 * ex, 0.30 * ey, -0.30 * ez), (0.16 * ex, 0.10 * ey, 0.22 * ez), rotation(-35)),
            (0.12, (0.20 * ex, -0.35 * ey, 0.10 * ez), (0.12 * ex, 0.14 * ey, 0.35 * ez), rotation(5, -20)),
            (-0.08, (-0.15 * ex, -0.25 * ey, -0.35 * ez), (0.10 * ex, 0.12 * ey, 0.10 * ez), rotation(40)),
        ]
        box = np.array([0.55 * r, 0.55 * r, 0.85 * h])
    elif kind == "plate":
        r, h = 0.90 * ex, 0.70 * ez
        out += [
            (1.0, (0, 0, 0), (r, 0.94 * r, h), rotation(0)),
            (-0.5, (-0.25 * ex, 0.10 * ey, 0.0), (0.30 * ex, 0.18 * ey, 0.55 * h), rotation(30)),
            (0.7, (0.30 * ex, -0.20 * ey, 0.2 * h), (0.15 * ex, 0.22 * ey, 0.45 * h), rotation(-15, 5)),
            (0.15, (0.05 * ex, 0.45 * ey, -0.2 * h), (0.25 * ex, 0.08 * ey, 0.40 * h), rotation(10)),
            (-0.1, (0.45 * ex, 0.25 * ey, 0.1 * h), (0.12 * ex, 0.12 * ey, 0.5 * h), rotation(0)),
        ]
        box = np.array([0.80 * r, 0.80 * r, 0.75 * h])
    else:
        raise ValueError(kind)
    unit = 2 * ex / 512  # bead sizes scale with the object, in voxels of a 512 grid
    for _ in range(60):
        c = rng.uniform(-1, 1, 3) * box
        if kind == "cone" and np.hypot(c[0], c[1]) > 0.75 * r:
            continue
        if kind == "plate" and np.hypot(c[0], c[1]) > 0.8 * r:
            continue
        size = rng.uniform(0.75, 3.0) * unit
        out.append(
            (rng.choice([0.8, -0.3, 0.3, 1.5]), tuple(c), (size, size * rng.uniform(0.8, 1.2), size),
             rotation(rng.uniform(0, 180)))
        )
    return out


def _metric(axes, rot):
    return rot @ np.diag(1 / np.asarray(axes, float) ** 2) @ rot.T


def line_integrals(origins, directions, ellipsoids):
    """Sum over ellipsoids of density x chord length; origins/directions are (..., 3) CuPy."""
    length = cp.sqrt((directions * directions).sum(-1))
    total = cp.zeros(origins.shape[:-1])
    for mu, c, axes, rot in ellipsoids:
        m = cp.asarray(_metric(axes, rot))
        d0 = origins - cp.asarray(c)
        a = cp.einsum("...i,ij,...j->...", directions, m, directions)
        b = cp.einsum("...i,ij,...j->...", d0, m, directions)
        cc = cp.einsum("...i,ij,...j->...", d0, m, d0) - 1
        total += mu * 2 * cp.sqrt(cp.maximum(b * b - a * cc, 0)) / a * length
    return total


def project(vectors: np.ndarray, rows: int, cols: int, ellipsoids, *, cone: bool, sub: int = 2):
    """Exact integrals in ASTRA (rows, views, cols) layout, averaged over sub x sub rays per pixel."""
    off = (cp.arange(sub) + 0.5) / sub - 0.5
    a = (cp.arange(cols)[:, None] - cols / 2 + 0.5 + off).reshape(1, 1, cols, sub, 1)
    b = (cp.arange(rows)[:, None] - rows / 2 + 0.5 + off).reshape(rows, sub, 1, 1, 1)
    out = np.empty((rows, len(vectors), cols), np.float32)
    for k, vec in enumerate(cp.asarray(vectors, cp.float64)):
        ray, centre, u, v = vec[0:3], vec[3:6], vec[6:9], vec[9:12]
        pixel = centre + a * u + b * v
        if cone:
            origins, directions = cp.broadcast_to(ray, pixel.shape), pixel - ray
        else:
            origins, directions = pixel, cp.broadcast_to(ray, pixel.shape)
        out[:, k, :] = line_integrals(origins, directions, ellipsoids).mean(axis=(1, 3)).get()
    return out


def voxelize(shape_zyx, low_xyz, voxel_xyz, ellipsoids, sub: int = 3) -> np.ndarray:
    """Mean density over sub^3 points per voxel, (z, y, x), bounded per ellipsoid."""
    nz, ny, nx = shape_zyx
    out = np.zeros(shape_zyx, np.float32)
    lo = np.asarray(low_xyz, float)
    vox = np.asarray(voxel_xyz, float)
    for mu, c, axes, rot in ellipsoids:
        m = cp.asarray(_metric(axes, rot))
        reach = np.max(axes)
        i0 = np.maximum(np.floor((np.asarray(c) - reach - lo) / vox).astype(int) - 1, 0)
        i1 = np.minimum(np.ceil((np.asarray(c) + reach - lo) / vox).astype(int) + 1, [nx, ny, nz])
        if np.any(i1 <= i0):
            continue
        fine = [
            lo[d] + (cp.arange(i0[d] * sub, i1[d] * sub) + 0.5) * vox[d] / sub - c[d] for d in range(3)
        ]
        for k in range(i0[2], i1[2]):
            z = fine[2][(k - i0[2]) * sub : (k - i0[2] + 1) * sub][:, None, None]
            y, x = fine[1][None, :, None], fine[0][None, None, :]
            q = (
                m[0, 0] * x * x + m[1, 1] * y * y + m[2, 2] * z * z
                + 2 * (m[0, 1] * x * y + m[0, 2] * x * z + m[1, 2] * y * z)
            )
            inside = (q <= 1).astype(cp.float32)
            ky, kx = i1[1] - i0[1], i1[0] - i0[0]
            frac = inside.reshape(sub, ky, sub, kx, sub).mean(axis=(0, 2, 4))
            out[k, i0[1] : i1[1], i0[0] : i1[0]] += mu * frac.get()
    return out
