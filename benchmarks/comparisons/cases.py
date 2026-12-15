"""Build comparison cases: geometry as ASTRA vectors, exact data, truth, noisy data.

Each case directory holds ``case.json`` (geometry description), ``data.npy`` (ASTRA
(rows, views, cols) float32 line integrals, noisy where stated), ``clean.npy`` and
``truth.npy`` ((z, y, x) float32). For ``walnut`` the data are the measured walnut
(2x2 binned, three orbits) split into fitted (even) and held-out (odd) views; the
truth is the authors' 50-iteration nonnegative least-squares reference.

    python cases.py cone512 cone1024 lamino512 walnut
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

C = Path(os.environ["C"])
W = Path(os.environ["W"])
I0 = 1.0e4  # incident photons per detector pixel
PEAK = 2.0  # largest line integral after scaling


def cone_vectors(n_views: int, sod: float, sdd: float, du: float, dv: float) -> np.ndarray:
    """ASTRA cone_vec rows for a circular orbit: object turns by +t, so the beam by -t."""
    vectors = np.zeros((n_views, 12))
    for k, t in enumerate(np.linspace(0, 2 * np.pi, n_views, endpoint=False)):
        c, s = np.cos(t), np.sin(t)
        r = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
        vectors[k, 0:3] = r @ [0.0, -sod, 0.0]
        vectors[k, 3:6] = r @ [0.0, sdd - sod, 0.0]
        vectors[k, 6:9] = r @ [du, 0.0, 0.0]
        vectors[k, 9:12] = r @ [0.0, 0.0, dv]
    return vectors


def lamino_vectors(n: int, nz: int, n_views: int, tilt_deg: float | None, nu: int, nv: int):
    """parallel3d_vec rows from TomoJAX's own geometry poses (x_obj = R^T(x_lab - t)).

    ``tilt_deg=None`` gives an axial parallel half-turn, otherwise a laminography full turn.
    """
    import tomojax as tj

    grid = tj.Grid(n, n, nz, 1.0, 1.0, 1.0)
    det = tj.Detector(nu, nv, 1.0, 1.0)
    if tilt_deg is None:
        angles = np.linspace(0, 180, n_views, endpoint=False)
        geometry = tj.ParallelGeometry(grid, det, angles)
    else:
        angles = np.linspace(0, 360, n_views, endpoint=False)
        geometry = tj.LaminographyGeometry(grid, det, angles, tilt=tilt_deg)
    vectors = np.zeros((n_views, 12))
    for k in range(n_views):
        pose = np.asarray(geometry.pose_matrix(k), np.float64)
        rot, t = pose[:3, :3], pose[:3, 3]
        vectors[k, 0:3] = rot.T @ [0.0, 1.0, 0.0]
        vectors[k, 3:6] = rot.T @ (np.array([det.center[0], 0.0, det.center[1]]) - t)
        vectors[k, 6:9] = rot.T @ [det.du, 0.0, 0.0]
        vectors[k, 9:12] = rot.T @ [0.0, 0.0, det.dv]
    return vectors, angles


def noisy(clean: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty_like(clean)
    for i in range(clean.shape[0]):  # row by row keeps host memory bounded
        counts = rng.poisson(I0 * np.exp(-clean[i].astype(np.float64)))
        out[i] = -np.log(np.maximum(counts, 0.5) / I0)
    return out


def build_sim(name: str, kind: str, n: int, nz: int, views: int, nu: int, nv: int, **geo) -> None:
    import phantom

    d = C / "data" / name
    d.mkdir(parents=True, exist_ok=True)
    extent = np.array([n / 2, n / 2, nz / 2], float)
    if kind == "cone":
        vectors = cone_vectors(views, geo["sod"], geo["sdd"], geo["du"], geo["du"])
        angles = np.linspace(0, 360, views, endpoint=False)
        ellipsoids = phantom.scene("cone", extent)
        proj_type = "cone_vec"
    elif kind == "parallel":
        vectors, angles = lamino_vectors(n, nz, views, None, nu, nv)
        ellipsoids = phantom.scene("cone", extent)
        proj_type = "parallel3d_vec"
    else:
        vectors, angles = lamino_vectors(n, nz, views, geo["tilt"], nu, nv)
        ellipsoids = phantom.scene("plate", extent)
        proj_type = "parallel3d_vec"
    clean = phantom.project(vectors, nv, nu, ellipsoids, cone=kind == "cone")
    edge = max(abs(clean[0]).max(), abs(clean[-1]).max(), abs(clean[:, :, 0]).max(), abs(clean[:, :, -1]).max())
    scale = PEAK / float(clean.max())
    clean *= scale
    truth = phantom.voxelize((nz, n, n), -extent, (1.0, 1.0, 1.0), ellipsoids) * scale
    data = noisy(clean, seed=n + views)
    np.save(d / "clean.npy", clean)
    np.save(d / "data.npy", data)
    np.save(d / "truth.npy", truth)
    info = {
        "name": name, "kind": kind, "type": proj_type, "n": n, "nz": nz, "views": views,
        "rows": nv, "cols": nu, "angles_deg": angles.tolist(), "vectors": vectors.tolist(),
        "window": {"x": [-n / 2, n / 2], "y": [-n / 2, n / 2], "z": [-nz / 2, nz / 2]},
        "voxel": 1.0, "edge_over_peak": float(edge * scale / PEAK), "I0": I0, "peak": PEAK,
        "noise_rel_l2": float(np.linalg.norm(data - clean) / np.linalg.norm(clean)),
        **geo,
    }
    (d / "case.json").write_text(json.dumps(info))
    print(name, {k: v for k, v in info.items() if k not in ("vectors", "angles_deg")}, flush=True)


def build_walnut_sparse(every: int = 20) -> None:
    """Every 20th fitted walnut view (180 of 3600 across the three orbits), same reference."""
    src = C / "data" / "walnut"
    d = C / "data" / f"walnut-sparse{every}"
    d.mkdir(parents=True, exist_ok=True)
    info = json.loads((src / "case.json").read_text())
    data = np.load(src / "data.npy", mmap_mode="r")
    keep = slice(0, None, every // 2)  # data.npy holds the even views already
    np.save(d / "data.npy", np.ascontiguousarray(data[:, keep]))
    (d / "truth.npy").unlink(missing_ok=True)
    (d / "truth.npy").symlink_to(src / "truth.npy")
    vectors = np.asarray(info["vectors"])[keep]
    info.update(name=d.name, views=int(len(vectors)), vectors=vectors.tolist())
    info.pop("held_vectors"), info.pop("held_views")
    (d / "case.json").write_text(json.dumps(info))
    print(d.name, data[:, keep].shape, flush=True)


def build_walnut() -> None:
    d = C / "data" / "walnut"
    d.mkdir(parents=True, exist_ok=True)
    with np.load(W / "astra-cone/full/walnut-bin2.npz") as stored:
        data, vectors = stored["data"], stored["vectors"]
    import imageio.v3 as iio

    files = sorted((W / "data/walnut/Walnut1/Reconstructions").glob("full_AGD_50_*.tiff"))
    truth = np.stack([np.asarray(iio.imread(f), np.float32) for f in files])
    np.save(d / "data.npy", np.ascontiguousarray(data[:, 0::2]))
    np.save(d / "held.npy", np.ascontiguousarray(data[:, 1::2]))
    np.save(d / "truth.npy", truth)
    info = {
        "name": "walnut", "kind": "walnut", "type": "cone_vec", "n": 501, "nz": 501,
        "views": int(data[:, 0::2].shape[1]), "held_views": int(data[:, 1::2].shape[1]),
        "rows": int(data.shape[0]), "cols": int(data.shape[2]),
        "vectors": vectors[0::2].tolist(), "held_vectors": vectors[1::2].tolist(),
        "window": {a: [-25.05, 25.05] for a in "xyz"}, "voxel": 0.1,
    }
    (d / "case.json").write_text(json.dumps(info))
    print("walnut", data.shape, truth.shape, flush=True)


CASES = {
    # Lab-like circular cone scans: magnification 2, one voxel per detector pixel at the axis.
    "cone512": dict(kind="cone", n=512, nz=512, views=512, nu=512, nv=564, sod=1024.0, sdd=2048.0, du=2.0),
    "cone1024": dict(kind="cone", n=1024, nz=1024, views=1024, nu=1024, nv=1126, sod=2048.0, sdd=4096.0, du=2.0),
    "cone128": dict(kind="cone", n=128, nz=128, views=128, nu=128, nv=141, sod=256.0, sdd=512.0, du=2.0),
    # Axial parallel half-turn (the scene of the cone cases), a 128-row band.
    "par512": dict(kind="parallel", n=512, nz=128, views=512, nu=512, nv=128),
    "par128": dict(kind="parallel", n=128, nz=32, views=128, nu=128, nv=32),
    # Laminography: a flat plate, 30 degree tilt (TomoJAX convention), full turn.
    "lamino512": dict(kind="lamino", n=512, nz=128, views=720, nu=640, nv=448, tilt=30.0),
    "lamino1024": dict(kind="lamino", n=1024, nz=256, views=1440, nu=1280, nv=896, tilt=30.0),
    "lamino128": dict(kind="lamino", n=128, nz=32, views=180, nu=160, nv=112, tilt=30.0),
}

if __name__ == "__main__":
    for name in sys.argv[1:]:
        if name == "walnut":
            build_walnut()
        elif name == "walnut-sparse20":
            build_walnut_sparse(20)
        else:
            build_sim(name, **CASES[name])
