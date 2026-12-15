"""Benchmark named solvers on the three calibrated Walnut1 orbits."""

import json
import logging
import os
import sys
import time
from pathlib import Path

import astra
import jax
import numpy as np
import tomojax as tj
from tomojax.recon import CGLSConfig, SIRTConfig
from walnut import load_orbits, volume_geometry
from _astra_cone import native

logging.getLogger("tifffile").setLevel(logging.ERROR)
case = sys.argv[1]
tigre_run = "--tigre" in sys.argv
dest = Path(case + "-tigre" if tigre_run else case)
dest.mkdir(exist_ok=True)
w = Path(os.environ["W"])
data, vec = load_orbits(w / "data/walnut/Walnut1", [1, 2, 3], 40, binning=12)
vg = volume_geometry(1)
n = vg["GridRowCount"]


def geom(data, v):
    return astra.create_proj_geom("cone_vec", data.shape[0], data.shape[2], v)


def forward(x, pg, vg):
    ident, y = astra.create_sino3d_gpu(x, pg, vg)
    astra.data3d.delete(ident)
    return y


def back(y, pg, vg):
    ident, x = astra.create_backprojection3d_gpu(np.ascontiguousarray(y), pg, vg)
    astra.data3d.delete(ident)
    return x


def phantom(size):
    z, y, x = np.ogrid[:size, :size, :size]
    z, y, x = [(a + 0.5) / size * 2 - 1 for a in (z, y, x)]
    outer = (x / 0.68) ** 2 + ((y - 0.07) / 0.76) ** 2 + ((z + 0.06) / 0.64) ** 2 < 1
    core = ((x - 0.21) / 0.26) ** 2 + ((y + 0.12) / 0.32) ** 2 + ((z - 0.09) / 0.42) ** 2 < 1
    pore = ((x + 0.23) / 0.14) ** 2 + ((y - 0.14) / 0.22) ** 2 + ((z + 0.12) / 0.31) ** 2 < 1
    return np.asarray(0.03 * outer + 0.025 * core - 0.022 * pore, np.float32)


def norm(x):
    return np.linalg.norm(np.asarray(x, np.float64))


def relative(x, ref):
    return float(norm(x - ref) / norm(ref))


fine = phantom(3 * n)
truth = fine.reshape(n, 3, n, 3, n, 3).mean(axis=(1, 3, 5))
if case == "sim":
    finevg = astra.create_vol_geom(3 * n, 3 * n, 3 * n)
    finevg["option"].update(vg["option"])
    data = forward(fine, geom(data, vec), finevg)
    np.save(dest / "truth.npy", truth[n // 2])
parts = []
for i in (0, 1):
    ys = np.ascontiguousarray(data[:, i::2])
    v = vec[i::2]
    pg = geom(ys, v)
    scan = tj.Scan.from_astra(ys, pg, vg)
    parts.append((ys, v, pg, scan))
ys, v, pg, scan = parts[0]


# Transform ASTRA-order arrays through the same import as the measured data.
def imported(y, pg):
    return np.asarray(tj.Scan.from_astra(y, pg, vg).projections)


af = imported(forward(truth, pg, vg), pg)
tf = np.asarray(tj.project(scan.geometry, truth))
R = dict(
    case=case,
    gpu=jax.devices()[0].device_kind,
    cpus=int(os.environ["SLURM_CPUS_PER_TASK"]),
    job=os.environ["SLURM_JOB_ID"],
    astra=astra.__version__,
    tomojax=tj.__version__,
    geometry_relative_l2=relative(tf, af),
    geometry_corr=float(np.corrcoef(af.ravel(), tf.ravel())[0, 1]),
    adjoint={},
    curves={},
)
print("geometry", R)
if R["geometry_corr"] < 0.98 or R["geometry_relative_l2"] > 0.15:
    raise ValueError("Forward projections disagree on asymmetric test object")
libraries = ("astra", "tomojax")
if tigre_run:
    import site

    site.addsitedir(str(w / "astra-cone/overlay"))
    import tigre
    import tigre.algorithms as algs
    from importlib.metadata import version
    from tigre_geometry import convert

    libraries = ("tigre",)
    g, angles = convert(v, ys.shape[::2], n)
    held_g, held_angles = convert(parts[1][1], ys.shape[::2], n)
    inputs = np.ascontiguousarray(ys.transpose(1, 0, 2))

    def tig_fp(x):
        return tigre.Ax(np.ascontiguousarray(x), g, angles, "Siddon")

    tig_probe = tig_fp(truth)
    ref = forward(truth, pg, vg).transpose(1, 0, 2)
    R["tigre"] = version("tigre")
    R["tigre_geometry_l2"] = relative(tig_probe, ref)
    R["tigre_geometry_corr"] = float(np.corrcoef(tig_probe.ravel(), ref.ravel())[0, 1])
    print("TIGRE geometry", R["tigre_geometry_l2"], R["tigre_geometry_corr"])
    if R["tigre_geometry_corr"] < 0.98 or R["tigre_geometry_l2"] > 0.10:
        raise ValueError("TIGRE geometry verification failed")
if "--trace-stop" in sys.argv:
    # The native routine prints the zero-based iteration at its final failed retry.
    algs.cgls(inputs, g, angles, 320, verbose=True)
    sys.exit(0)
if "--swap" in sys.argv:
    # The same ASTRA FP and the same recurrence in both arms; replace only B.
    rows = []
    for bp in ("astra", "tomojax"):

        def transpose(y):
            if bp == "astra":
                return back(y, pg, vg)
            # Importer may reverse detector columns; determine once below.
            z = y.transpose(1, 0, 2)
            return np.asarray(tj.backproject(scan.geometry, z[:, :, ::-1] if flip else z))

        flip = np.array_equal(np.asarray(scan.projections), ys.transpose(1, 0, 2)[:, :, ::-1])
        x = np.zeros_like(truth)
        residual = ys.copy()
        direction = transpose(residual)
        gamma = np.vdot(direction, direction)
        for k in range(1, 81):
            q = forward(direction, pg, vg)
            alpha = gamma / np.vdot(q, q)
            x += alpha * direction
            residual -= alpha * q
            gradient = transpose(residual)
            new = np.vdot(gradient, gradient)
            direction = gradient + (new / gamma) * direction
            gamma = new
            if k in (5, 10, 20, 40, 80):
                row = dict(back=bp, k=k, used=relative(forward(x, pg, vg), ys))
                rows.append(row)
                print(row)
    Path(case + "-swap.json").write_text(
        json.dumps(dict(job=os.environ["SLURM_JOB_ID"], rows=rows), indent=2)
    )
    sys.exit(0)
for lib in libraries:
    probes = []
    rng = np.random.default_rng(42)
    for i in range(6):
        draw = rng.random if i == 0 else rng.standard_normal
        x = draw(truth.shape, dtype=np.float32)
        y = draw(ys.shape, dtype=np.float32)
        if lib == "astra":
            ax = forward(x, pg, vg)
            by = back(y, pg, vg)
        elif lib == "tigre":
            y = np.ascontiguousarray(y.transpose(1, 0, 2))
            ax = tig_fp(x)
            by = tigre.Atb(y, g, angles, "matched")
            lhs = float(np.vdot(ax.astype("d"), y))
            rhs = float(np.vdot(x.astype("d"), tigre.Atb(y, g, angles, "FDK")))
            R["adjoint"].setdefault("tigre_sirt_unweighted", []).append(
                dict(lhs=lhs, rhs=rhs, mismatch=abs(lhs - rhs) / max(abs(lhs), abs(rhs)))
            )
        else:
            y = imported(y, pg)
            ax = np.asarray(tj.project(scan.geometry, x))
            by = np.asarray(tj.backproject(scan.geometry, y))
        lhs = float(np.vdot(ax.astype("d"), y))
        rhs = float(np.vdot(x.astype("d"), by))
        probes.append(dict(lhs=lhs, rhs=rhs, mismatch=abs(lhs - rhs) / max(abs(lhs), abs(rhs))))
    R["adjoint"][lib] = probes
for lib in libraries:
    for method in ("cgls", "sirt"):
        label = f"{lib}_{method}"
        curve = R["curves"][label] = []
        for k in (0, 1, 5, 10, 20, 40, 80, 160, 320):
            warmup = k == 0
            k = max(1, k)
            start = time.perf_counter()
            if lib == "astra":
                vol = native(ys.transpose(1, 0, 2), v, vg, method=method, iterations=k)
            elif lib == "tigre":
                solve = getattr(algs, method)
                vol = solve(inputs, g, angles, k, verbose=False)
            else:
                cfg = (
                    CGLSConfig(iterations=k, tolerance=0.0)
                    if method == "cgls"
                    else SIRTConfig(iterations=k, lower_bound=0.0)
                )
                vol = np.asarray(tj.reconstruct(scan, method, config=cfg).volume)
            seconds = time.perf_counter() - start
            if warmup:
                continue
            row = dict(iterations=k, seconds=seconds)
            for split, (target, _, score_pg, s) in zip(("used", "held"), parts):
                row["astra_" + split] = relative(forward(vol, score_pg, vg), target)
                row["tomojax_" + split] = relative(
                    np.asarray(tj.project(s.geometry, vol)), np.asarray(s.projections)
                )
            if tigre_run:
                row["tigre_used"] = relative(tig_fp(vol), inputs)
                row["tigre_held"] = relative(
                    tigre.Ax(vol, held_g, held_angles, "Siddon"), parts[1][0].transpose(1, 0, 2)
                )
            if case == "sim":
                row["error"] = relative(vol, truth)
            curve.append(row)
            np.save(dest / f"{label}-{k}.npy", vol[n // 2])
            (dest / "result.json").write_text(json.dumps(R, indent=2))
            print(label, row, flush=True)
