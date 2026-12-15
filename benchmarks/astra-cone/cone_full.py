"""Cone-beam CGLS and SIRT convergence on Walnut1 at the published reference sampling.

The detector is binned 2 x 2 to 486 rows by 384 columns, 0.0992 mm per pixel at
the rotation axis, and reconstructed on the authors' 501^3 grid of 0.1 mm voxels.
All 1200 views of each of the three orbits are used: even views are fitted and
odd views are held out, 1800 of each.

``sim`` keeps the walnut's calibrated views and replaces the measured data with
exact line integrals through the 51^3 study's three ellipsoids, shrunk by
PHANTOM_SCALE so that every view sees the whole object, averaged over the 2 x 2
native detector pixels that each binned pixel covers. The truth is the
ellipsoids' mean over 4^3 samples in each voxel.

Run one library per job from ``$W/astra-cone``:

    python cone_full.py walnut --library astra
    python cone_full.py sim --library tigre
    python cone_full.py sim --library tomojax --method cgls --out sim-tomojax-cgls
    python cone_full.py walnut --swap
    python cone_full.py walnut --library astra tomojax tigre --iterations 1,10 --out probe

The first job reads the TIFFs and caches the binned walnut data; ``sim`` reads
the calibrated views from that cache.
"""

import argparse
import contextlib
import io
import json
import logging
import os
import socket
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import astra
import cupy as cp
import jax
import numpy as np
import tomojax as tj
from _astra_cone import Operators, native
from tomojax.recon import CGLSConfig, SIRTConfig
from walnut import load_orbits, volume_geometry

# Requested budgets about sqrt(2) apart; every one is a separate solve from zero.
CHECKPOINTS = (1, 2, 3, 5, 7, 10, 14, 20, 28, 40, 57, 80, 113, 160, 226, 320, 453, 640, 905, 1280)
BINNING = 2
VOXELS_PER_MM = 10
TRUTH_SAMPLES = 4
# Centre and semi-axes (x, y, z) in half-widths of the volume cube, and attenuation per mm.
# At full size the outer ellipsoid reaches 20.8 mm from the axis, past the 18.3 mm
# lateral field of view; PHANTOM_SCALE brings it to 16.6 mm.
PHANTOM_SCALE = 0.8
ELLIPSOIDS = (
    ((0.0, 0.07, -0.06), (0.68, 0.76, 0.64), 0.03),
    ((0.21, -0.12, 0.09), (0.26, 0.32, 0.42), 0.025),
    ((-0.23, 0.14, -0.12), (0.14, 0.22, 0.31), -0.022),
)
TOMOJAX_INFO = (
    "effective_iterations",
    "termination",
    "residual_recomputations",
    "projector_backend",
)


@dataclass
class Split:
    """One set of views in ASTRA layout and as the TomoJAX scan imported from it."""

    data: np.ndarray  # (rows, views, columns), contiguous
    vectors: np.ndarray
    pg: dict[str, Any]
    scan: tj.Scan
    imported: np.ndarray  # scan.projections on the host


def norm(x):
    return float(np.linalg.norm(np.asarray(x, np.float64).ravel()))


def relative(x, ref):
    return norm(np.asarray(x, np.float64) - ref) / norm(ref)


def forward(x, pg, vg):
    ident, y = astra.create_sino3d_gpu(x, pg, vg)
    astra.data3d.delete(ident)
    return y


def back(y, pg, vg):
    ident, x = astra.create_backprojection3d_gpu(np.ascontiguousarray(y), pg, vg)
    astra.data3d.delete(ident)
    return x


def half_width(vg):
    return vg["option"]["WindowMaxX"]


def ellipsoids(half):
    """ELLIPSOIDS in mm: centre, semi-axes and attenuation per mm."""
    size = half * PHANTOM_SCALE
    return [(np.multiply(c, size), np.multiply(a, size), mu) for c, a, mu in ELLIPSOIDS]


def voxel_truth(n, half):
    """Mean attenuation of the ellipsoids over TRUTH_SAMPLES^3 points per voxel, (z, y, x)."""
    s = TRUTH_SAMPLES
    voxel = 2 * half / n
    fine = -half + (cp.arange(n * s) + 0.5) * voxel / s
    out = np.empty((n, n, n), np.float32)
    for k in range(n):
        z = fine[k * s : (k + 1) * s, None, None]
        y, x = fine[None, :, None], fine[None, None, :]
        total = cp.zeros((s, n * s, n * s))
        for c, a, mu in ellipsoids(half):
            inside = ((x - c[0]) / a[0]) ** 2 + ((y - c[1]) / a[1]) ** 2 + ((z - c[2]) / a[2]) ** 2
            total += mu * (inside < 1)
        out[k] = total.reshape(s, n, s, n, s).mean(axis=(0, 2, 4)).get()
    return out


def line_integrals(vectors, rows, cols, half):
    """Exact ellipsoid line integrals in ASTRA layout, averaged over BINNING^2 rays per pixel."""
    offsets = (cp.arange(BINNING) + 0.5) / BINNING - 0.5
    a = (cp.arange(cols)[:, None] - cols / 2 + 0.5 + offsets).reshape(1, 1, cols, BINNING, 1)
    b = (cp.arange(rows)[:, None] - rows / 2 + 0.5 + offsets).reshape(rows, BINNING, 1, 1, 1)
    out = np.empty((rows, len(vectors), cols), np.float32)
    for view, vec in enumerate(cp.asarray(vectors)):
        source, centre, u, v = vec[0:3], vec[3:6], vec[6:9], vec[9:12]
        ray = centre + a * u + b * v - source
        length = cp.sqrt((ray * ray).sum(-1))
        total = cp.zeros(ray.shape[:-1])
        for c, ax, mu in ellipsoids(half):
            c, ax = cp.asarray(c), cp.asarray(ax)
            o, d = (source - c) / ax, ray / ax
            qa = (d * d).sum(-1)
            qb = 2 * (d * o).sum(-1)
            qc = (o * o).sum() - 1
            disc = cp.maximum(qb * qb - 4 * qa * qc, 0)
            total += mu * cp.sqrt(disc) / qa * length
        out[:, view, :] = total.mean(axis=(1, 3)).get()
    return out


def make_split(data, vectors, vg):
    data = np.ascontiguousarray(data)
    pg = astra.create_proj_geom("cone_vec", data.shape[0], data.shape[2], vectors)
    scan = tj.Scan.from_astra(data, pg, vg)
    return Split(data, vectors, pg, scan, np.asarray(scan.projections))


def column_flip(split):
    """Whether TomoJAX's import reversed detector columns; it must be one or the other."""
    astra_views = split.data.transpose(1, 0, 2)
    if np.array_equal(split.imported, astra_views):
        return False
    if np.array_equal(split.imported, astra_views[:, :, ::-1]):
        return True
    raise ValueError("TomoJAX import is neither ASTRA's layout nor its column reversal")


def score(vol, splits, vg, truth, tigre_scorers=None):
    row = {}
    for name, split in zip(("used", "held"), splits):
        row["astra_" + name] = relative(forward(vol, split.pg, vg), split.data)
        row["tomojax_" + name] = relative(tj.project(split.scan.geometry, vol), split.imported)
        if tigre_scorers is not None:
            project, target = tigre_scorers[name]
            row["tigre_" + name] = relative(project(vol), target)
    if truth is not None:
        row["error"] = relative(vol, truth)
    return row


class Tigre:
    """TIGRE 3.3.1 from the study's overlay, on the same views as ASTRA and TomoJAX."""

    def __init__(self, w, fit, held, n, voxel):
        import site

        site.addsitedir(str(w / "astra-cone/overlay"))
        from importlib.metadata import version

        import tigre
        import tigre.algorithms as algs

        from tigre_geometry import convert

        self.tigre, self.algs, self.version = tigre, algs, version("tigre")
        shape = (fit.data.shape[0], fit.data.shape[2])
        self.g, self.angles = convert(fit.vectors, shape, n, voxel)
        self.held_g, self.held_angles = convert(held.vectors, shape, n, voxel)
        self.inputs = np.ascontiguousarray(fit.data.transpose(1, 0, 2))
        self.held_inputs = np.ascontiguousarray(held.data.transpose(1, 0, 2))

    def project(self, x, held=False):
        g, angles = (self.held_g, self.held_angles) if held else (self.g, self.angles)
        return self.tigre.Ax(np.ascontiguousarray(x), g, angles, "Siddon")

    def scorers(self):
        return {
            "used": (self.project, self.inputs),
            "held": (lambda x: self.project(x, held=True), self.held_inputs),
        }


def adjoint_probes(lib, fit, vg, tig, shape):
    """|<Ax,y> - <x,By>| / max(|.|) for one positive and five signed random draws."""
    rng = np.random.default_rng(42)
    probes, fdk = [], []
    for i in range(6):
        draw = rng.random if i == 0 else rng.standard_normal
        x = draw(shape, dtype=np.float32)
        y = draw(fit.data.shape, dtype=np.float32)
        if lib == "astra":
            ax, by = forward(x, fit.pg, vg), back(y, fit.pg, vg)
        elif lib == "tigre":
            y = np.ascontiguousarray(y.transpose(1, 0, 2))
            ax = tig.project(x)
            by = tig.tigre.Atb(y, tig.g, tig.angles, "matched")
            unweighted = tig.tigre.Atb(y, tig.g, tig.angles, "FDK")
            fdk.append(inner_products(ax, y, x, unweighted))
        else:
            y = np.asarray(tj.Scan.from_astra(y, fit.pg, vg).projections)
            ax = np.asarray(tj.project(fit.scan.geometry, x))
            by = np.asarray(tj.backproject(fit.scan.geometry, y))
        probes.append(inner_products(ax, y, x, by))
        print(lib, "adjoint", probes[-1], flush=True)
    return probes, fdk


def inner_products(ax, y, x, by):
    lhs = float(np.dot(np.ravel(ax).astype("d"), np.ravel(y).astype("d")))
    rhs = float(np.dot(np.ravel(x).astype("d"), np.ravel(by).astype("d")))
    return {"lhs": lhs, "rhs": rhs, "mismatch": abs(lhs - rhs) / max(abs(lhs), abs(rhs))}


def solve(lib, method, k, fit, vg, tig):
    """One uninterrupted solver call from zero; returns the volume and solver notes."""
    if lib == "astra":
        return native(fit.data.transpose(1, 0, 2), fit.vectors, vg, method=method, iterations=k), {}
    if lib == "tigre":
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            vol = getattr(tig.algs, method)(tig.inputs, tig.g, tig.angles, k, verbose=False)
        message = log.getvalue().strip()
        return vol, {"stdout": message} if message else {}
    cfg = (
        CGLSConfig(iterations=k, tolerance=0.0)
        if method == "cgls"
        else SIRTConfig(iterations=k, lower_bound=0.0)
    )
    rec = tj.reconstruct(fit.scan, method, config=cfg)
    vol = np.asarray(rec.volume)
    return vol, {key: rec.info[key] for key in TOMOJAX_INFO if key in rec.info}


def swap(fit, held, vg, truth, checkpoints, R, write):
    """Textbook FP32 CGLS from zero with ASTRA's FP; only the backprojector differs."""
    flip = column_flip(fit)
    R["swap"] = {"column_flip": flip, "rows": []}
    shape = (vg["GridSliceCount"], vg["GridRowCount"], vg["GridColCount"])
    with Operators(fit.data.transpose(1, 0, 2), fit.vectors, vg, [slice(None)]) as ops:
        part = ops.parts[0]

        def dot(a, b):
            return float(cp.sum(a * b, dtype=cp.float64))

        def tomojax_back(r, out):
            z = r.transpose(1, 0, 2)
            z = jax.dlpack.from_dlpack(cp.ascontiguousarray(z[:, :, ::-1] if flip else z))
            out[...] = cp.from_dlpack(tj.backproject(fit.scan.geometry, z))

        arms = (("astra", lambda r, out: ops.back(r, part, out)), ("tomojax", tomojax_back))
        for bp, transpose in arms:
            start = time.perf_counter()
            solving = 0.0  # seconds in the recurrence, excluding scoring
            x = cp.zeros(shape, cp.float32)
            gradient = cp.empty_like(x)
            residual = ops.measured(part)
            transpose(residual, gradient)
            direction, gamma = gradient.copy(), dot(gradient, gradient)
            for k in range(1, max(checkpoints) + 1):
                q = ops.forward(direction, part)
                alpha = gamma / dot(q, q)
                x += alpha * direction
                residual -= alpha * q
                del q
                transpose(residual, gradient)
                new = dot(gradient, gradient)
                direction *= new / gamma
                direction += gradient
                gamma = new
                if k in checkpoints:
                    cp.cuda.runtime.deviceSynchronize()
                    solving += time.perf_counter() - start
                    row = {"back": bp, "iterations": k, "seconds": solving}
                    row |= score(x.get(), (fit, held), vg, truth)
                    R["swap"]["rows"].append(row)
                    write()
                    print("swap", row, flush=True)
                    start = time.perf_counter()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("case", choices=("walnut", "sim"))
    p.add_argument("--library", nargs="+", choices=("astra", "tomojax", "tigre"), default=())
    p.add_argument("--method", nargs="+", choices=("cgls", "sirt"), default=("cgls", "sirt"))
    p.add_argument("--swap", action="store_true", help="run the backprojector substitution")
    p.add_argument("--iterations", default=",".join(map(str, CHECKPOINTS)))
    p.add_argument("--out", help="folder under full/ (default: CASE-LIBRARY or CASE-swap)")
    args = p.parse_args()
    if bool(args.library) == args.swap:
        p.error("give either --library or --swap")
    checkpoints = sorted({int(k) for k in args.iterations.split(",")})
    logging.getLogger("tifffile").setLevel(logging.ERROR)
    w = Path(os.environ["W"])
    dest = Path("full") / (args.out or "-".join([args.case, *(args.library or ["swap"])]))
    dest.mkdir(parents=True, exist_ok=True)

    start = time.perf_counter()
    cache = Path("full/walnut-bin2.npz")
    data, vectors = load_orbits(
        w / "data/walnut/Walnut1", [1, 2, 3], 1, cache=cache, binning=BINNING
    )
    vg = volume_geometry(VOXELS_PER_MM)
    n, half = vg["GridRowCount"], half_width(vg)
    phantom = voxel_truth(n, half)
    R = {
        "case": args.case,
        "job": os.environ["SLURM_JOB_ID"],
        "host": socket.gethostname(),
        "gpu": jax.devices()[0].device_kind,
        "cpus": int(os.environ["SLURM_CPUS_PER_TASK"]),
        "astra": astra.__version__,
        "tomojax": tj.__version__,
        "detector": [data.shape[0], data.shape[2]],
        "views": {"fitted": data.shape[1] // 2, "held": data.shape[1] - data.shape[1] // 2},
        "grid": n,
        "voxel_mm": 2 * half / n,
    }
    if args.case == "sim":
        data = line_integrals(vectors, data.shape[0], data.shape[2], half)
        # Zero on the outermost detector rows and columns: no view truncates the phantom.
        edges = [data[0], data[-1], data[:, :, 0], data[:, :, -1]]
        R["edge_max_over_max"] = float(max(e.max() for e in edges) / data.max())
        if R["edge_max_over_max"] > 0:
            raise ValueError("The phantom extends past the detector in some view")
        np.save(dest / "truth.npy", phantom[n // 2])
    R["prepare_seconds"] = time.perf_counter() - start
    fit = make_split(data[:, 0::2], vectors[0::2], vg)
    held = make_split(data[:, 1::2], vectors[1::2], vg)
    del data
    truth = phantom if args.case == "sim" else None

    def write():
        (dest / "result.json").write_text(json.dumps(R, indent=2) + "\n")

    # The asymmetric phantom projected by both libraries checks orientation, scale and offsets.
    af = np.asarray(tj.Scan.from_astra(forward(phantom, fit.pg, vg), fit.pg, vg).projections)
    tf = np.asarray(tj.project(fit.scan.geometry, phantom))
    R["geometry_relative_l2"] = relative(tf, af)
    R["geometry_corr"] = float(np.corrcoef(af.ravel(), tf.ravel())[0, 1])
    if args.case == "sim":
        R["analytic_vs_astra_l2"] = relative(forward(phantom, fit.pg, vg), fit.data)
    print({k: v for k, v in R.items()}, flush=True)
    if R["geometry_corr"] < 0.98 or R["geometry_relative_l2"] > 0.15:
        raise ValueError("Forward projections disagree on asymmetric test object")
    if args.swap:
        swap(fit, held, vg, truth, checkpoints, R, write)
        return

    tig = None
    if "tigre" in args.library:
        tig = Tigre(w, fit, held, n, 2 * half / n)
        probe = tig.project(phantom)
        ref = forward(phantom, fit.pg, vg).transpose(1, 0, 2)
        R["tigre"] = tig.version
        R["tigre_geometry_l2"] = relative(probe, ref)
        R["tigre_geometry_corr"] = float(np.corrcoef(probe.ravel(), ref.ravel())[0, 1])
        print("TIGRE geometry", R["tigre_geometry_l2"], R["tigre_geometry_corr"], flush=True)
        if R["tigre_geometry_corr"] < 0.98 or R["tigre_geometry_l2"] > 0.10:
            raise ValueError("TIGRE geometry verification failed")
    R["adjoint"], R["curves"] = {}, {}
    for lib in args.library:
        R["adjoint"][lib], fdk = adjoint_probes(lib, fit, vg, tig, phantom.shape)
        if fdk:
            R["adjoint"]["tigre_sirt_unweighted"] = fdk
        write()
    for lib in args.library:
        for method in args.method:
            label = f"{lib}_{method}"
            curve = R["curves"][label] = []
            solve(lib, method, 1, fit, vg, tig)  # untimed warm-up
            for k in checkpoints:
                start = time.perf_counter()
                vol, notes = solve(lib, method, k, fit, vg, tig)
                seconds = time.perf_counter() - start
                row = {"iterations": k, "seconds": seconds} | notes
                row |= score(vol, (fit, held), vg, truth, tig.scorers() if lib == "tigre" else None)
                curve.append(row)
                np.save(dest / f"{label}-{k}.npy", vol[n // 2])
                write()
                print(label, row, flush=True)


if __name__ == "__main__":
    main()
