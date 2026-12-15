"""Render deterministic noisy Gaussian-mixture CT with analytic ray integrals at native pitch."""

from dataclasses import replace
from pathlib import Path
import os
import numpy as np
from fit_alignment import phantom, scan_rays, score
from scipy.spatial.transform import Rotation
import tomojax as tj
from tomojax.geometry import grid_volume_origin


def geometry(kind, rows, cols, views):
    cone = kind == "cone"
    pitch = (72 if cone else 48) / cols
    det = tj.Detector(cols, rows, pitch, pitch)
    grid = tj.Grid(cols, cols, rows, 48 / cols, 48 / cols, 48 / cols)
    angles = np.linspace(0, 180 if kind == "parallel" else 360, views, endpoint=False)
    if cone:
        nominal = tj.ConeGeometry(grid, det, angles, tj.ConeBeam(192, 288))
    elif kind == "lamino":
        nominal = tj.LaminographyGeometry(grid, det, angles, tilt=-30.9)
    else:
        nominal = tj.ParallelGeometry(grid, det, angles)
    return nominal


def trajectory(kind, dims):
    views, rows, cols = dims
    nominal = geometry(kind, rows, cols, views)
    true = replace(nominal, tilt=-34.5) if kind == "lamino" else nominal
    at = np.linspace(0, 1, views)
    rng = np.random.default_rng(3789)
    poses = np.zeros((views, 6))
    poses[:, 3] = (
        (3 * np.sin(4 * np.pi * at) + 2 * (at > 0.44) + rng.normal(0, 0.45, views)) * 48 / cols
    )
    poses[:, 4] = (
        (4 * np.cos(2 * np.pi * at) - 1.2 * (at > 0.74) + rng.normal(0, 0.45, views)) * 48 / cols
    )
    poses[:, :2] = rng.normal(0, 0.1, (views, 2))
    poses -= poses.mean(axis=0)
    dummy = np.broadcast_to(np.float32(0), dims)
    truth = scan_rays(tj.Scan(dummy, true).with_poses(poses))
    return nominal, truth


def make(kind, dims):
    views, rows, cols = dims
    nominal, truth = trajectory(kind, dims)
    root = Path(os.environ["A"]) / "runs"
    name = f"twin-{kind}-{views}-{rows}-{cols}"
    path = root / (name + ".npy")
    if not path.exists():
        import cupy as cp

        temp = root / (name + f"-{os.getpid()}.npy")
        out = np.lib.format.open_memmap(temp, mode="w+", dtype="f4", shape=dims)
        v, u = cp.meshgrid(
            cp.arange(rows, dtype="f4") - (rows - 1) / 2,
            cp.arange(cols, dtype="f4") - (cols - 1) / 2,
            indexing="ij",
        )
        # For each component evaluate the quadratic along a detector ray as a polynomial in u,v.
        # The point/direction polynomials avoid constructing three detector-sized vector fields.
        rng_noise = np.random.default_rng(9761)
        ring = cp.asarray(np.random.default_rng(359).normal(0, 0.002, cols).astype("f4"))
        centers, matrices, amps = phantom()
        for i in range(views):
            origin, us, vs, beam = (
                (value[i] for value in truth[:4])
                if isinstance(truth, tuple)
                else (truth.center[i], truth.u[i], truth.v[i], truth.beam[i])
            )
            intensity = cp.zeros((rows, cols), "f4")
            for center, m, amp in zip(centers, matrices, amps, strict=True):
                if truth.cone:
                    off = beam - center
                    direction = origin - beam
                    a = (
                        direction @ m @ direction
                        + (2 * us @ m @ direction) * u
                        + (2 * vs @ m @ direction) * v
                        + (us @ m @ us) * u * u
                        + (vs @ m @ vs) * v * v
                        + (2 * us @ m @ vs) * u * v
                    )
                    b = direction @ m @ off + (us @ m @ off) * u + (vs @ m @ off) * v
                    c = off @ m @ off
                    length = cp.sqrt(
                        (direction @ direction)
                        + (2 * us @ direction) * u
                        + (2 * vs @ direction) * v
                        + (us @ us) * u * u
                        + (vs @ vs) * v * v
                        + (2 * us @ vs) * u * v
                    )
                else:
                    off = origin - center
                    a = beam @ m @ beam
                    b = beam @ m @ off + (beam @ m @ us) * u + (beam @ m @ vs) * v
                    c = (
                        off @ m @ off
                        + (2 * us @ m @ off) * u
                        + (2 * vs @ m @ off) * v
                        + (us @ m @ us) * u * u
                        + (vs @ m @ vs) * v * v
                        + (2 * us @ m @ vs) * u * v
                    )
                    length = 1
                intensity += amp * cp.sqrt(2 * np.pi / a) * length * cp.exp(-0.5 * (c - b * b / a))
            # Shot noise in log space at 20,000 incident counts (normal approximation).
            intensity += ring + cp.asarray(
                rng_noise.standard_normal((rows, cols), dtype=np.float32)
            ) * cp.sqrt(cp.exp(intensity) / 20000)
            out[i] = intensity.get()
        out.flush()
        del out
        temp.replace(path)
    return tj.Scan(np.load(path, mmap_mode="r"), nominal), truth


def metrics(result, truth):
    from fit_alignment import density

    rms, worst, gauge = score(scan_rays(result.scan), truth)
    grid = result.grid
    volume = np.asarray(result.image)
    origins = grid_volume_origin(grid)
    error = norm = 0.0
    for i, plane in enumerate(volume):
        yy, xx = np.indices(plane.shape)
        world = np.stack(
            (
                xx * grid.vx + origins[0],
                yy * grid.vy + origins[1],
                np.full_like(xx, i, dtype=float) * grid.vz + origins[2],
            ),
            axis=-1,
        )
        points = (world - gauge[3:]) @ Rotation.from_rotvec(gauge[:3]).as_matrix()
        ideal = density(points)
        error += np.sum((plane - ideal) ** 2)
        norm += np.sum(ideal**2)
    return dict(landmark_rms_px=rms, worst_view_px=worst, image_relative_l2=np.sqrt(error / norm))
