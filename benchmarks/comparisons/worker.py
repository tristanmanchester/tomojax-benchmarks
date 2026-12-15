"""One library, one case, one task, in a fresh process.

    python worker.py LIBRARY CASE TASK [--budgets 5,10,20] [--weights ...] [--relax R] [--tag NAME]

LIBRARY: tomojax, astra, tigre, leap, cil. TASK: check (forward projection of the
truth against the exact data), adjoint, fdk, cgls, sirt, fista, default.

Every library receives the same host arrays in its own layout (prepared outside the
timer) and returns a host volume; timings are host to host. Peak GPU memory is the
largest NVML device reading during the timed calls, minus the reading before the
library was imported (so it includes each library's CUDA context).

SIRT: every library keeps voxels nonnegative. ``--relax R`` sets the update scale
(TomoJAX ``relaxation``, ASTRA ``Relaxation``, TIGRE ``lmbda``, CIL
``set_relaxation_parameter``); without it each library uses its own default
(TomoJAX 1.75 for plain SIRT, ASTRA 1, TIGRE 1, CIL 1, LEAP a fixed 0.9 it does not
expose). CGLS is unconstrained in every library.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import socket
import sys
import time
from pathlib import Path

import numpy as np

C = Path(os.environ["C"])
HERE = Path(__file__).resolve().parent


# ----------------------------------------------------------------------------- memory
class GpuMemory:
    """Samples device memory in use every 10 ms; ``window()`` records the peak inside.

    The sampler is a separate process: TIGRE and CIL hold the Python lock during their GPU
    calls, which starves a sampling thread and under-reports their peaks.
    """

    def __init__(self) -> None:
        import multiprocessing as mp

        import pynvml

        pynvml.nvmlInit()
        if pynvml.nvmlDeviceGetCount() == 1:
            self.index = 0
        else:
            self.index = int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
        handle = pynvml.nvmlDeviceGetHandleByIndex(self.index)
        self.name = pynvml.nvmlDeviceGetName(handle)
        self.baseline = pynvml.nvmlDeviceGetMemoryInfo(handle).used
        ctx = mp.get_context("fork")  # before any CUDA context exists; the child uses NVML only
        self._active = ctx.Value("b", 0, lock=False)
        self._peak = ctx.Value("q", 0, lock=False)
        self._proc = ctx.Process(target=_sample, args=(self.index, self._active, self._peak), daemon=True)
        self._proc.start()
        self.peak = 0

    @contextlib.contextmanager
    def window(self):
        self._peak.value = 0
        self._active.value = 1
        time.sleep(0.03)
        try:
            yield
        finally:
            time.sleep(0.03)
            self._active.value = 0
            self.peak = self._peak.value

    def peak_gib(self) -> float:
        return (self.peak - self.baseline) / 2**30


def _sample(index, active, peak) -> None:
    import pynvml

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(index)
    while True:
        if active.value:
            peak.value = max(peak.value, pynvml.nvmlDeviceGetMemoryInfo(handle).used)
        time.sleep(0.01)


# ----------------------------------------------------------------------------- case
class Case:
    def __init__(self, name: str) -> None:
        self.dir = C / "data" / name
        self.info = json.loads((self.dir / "case.json").read_text())
        self.name = name
        self.vectors = np.asarray(self.info["vectors"], np.float64)
        self.rows, self.cols, self.views = self.info["rows"], self.info["cols"], self.info["views"]
        self.nz = self.info["nz"]
        self.n = self.info["n"]
        self.cone = self.info["type"] == "cone_vec"
        self.voxel = float(self.info["voxel"])
        self.data = np.load(self.dir / "data.npy")  # (rows, views, cols)
        self.truth = np.load(self.dir / "truth.npy", mmap_mode="r")
        self.held = None
        self.walnut = self.info["kind"] == "walnut"
        if (self.dir / "held.npy").exists():
            self.held = np.load(self.dir / "held.npy", mmap_mode="r")
            self.held_vectors = np.asarray(self.info["held_vectors"], np.float64)

    def vol_geom(self) -> dict:
        w = self.info["window"]
        return {
            "GridColCount": self.n, "GridRowCount": self.n, "GridSliceCount": self.nz,
            "option": {"WindowMinX": w["x"][0], "WindowMaxX": w["x"][1], "WindowMinY": w["y"][0],
                       "WindowMaxY": w["y"][1], "WindowMinZ": w["z"][0], "WindowMaxZ": w["z"][1]},
        }

    def proj_geom(self, vectors=None) -> dict:
        v = self.vectors if vectors is None else vectors
        return {"type": self.info["type"], "DetectorRowCount": self.rows, "DetectorColCount": self.cols,
                "Vectors": v}

    def fov_mask(self) -> np.ndarray:
        """Field-of-view cylinder: radius and half height 0.45 of the grid (all sims are inside it)."""
        n, nz = self.n, self.nz
        y, x = np.mgrid[:n, :n] - (n - 1) / 2
        disk = np.hypot(x, y) <= 0.45 * n
        z = np.abs(np.arange(nz) - (nz - 1) / 2) <= 0.45 * nz
        return z[:, None, None] & disk[None]


def rel(a, b, mask=None) -> float:
    a = np.asarray(a, np.float64)
    b = np.asarray(b, np.float64)
    if mask is not None:
        a, b = a[mask], b[mask]
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def chunked_rel(vol, truth, mask) -> dict:
    """Relative L2 of the whole volume and inside the field-of-view cylinder, slab by slab."""
    num = den = num_in = den_in = 0.0
    for k in range(vol.shape[0]):
        d = np.asarray(vol[k], np.float64) - np.asarray(truth[k], np.float64)
        t = np.asarray(truth[k], np.float64)
        num += (d * d).sum()
        den += (t * t).sum()
        if mask is not None:
            m = mask[k]
            num_in += (d[m] ** 2).sum()
            den_in += (t[m] ** 2).sum()
    out = {"error": float(np.sqrt(num / den))}
    if mask is not None:
        out["error_fov"] = float(np.sqrt(num_in / den_in))
    return out


# ----------------------------------------------------------------------------- libraries
class TomoJAX:
    def __init__(self, case: Case) -> None:
        import tomojax as tj

        self.tj, self.case = tj, case
        self.version = tj.__version__
        if case.cone:
            self.scan = tj.Scan.from_astra(case.data, case.proj_geom(), case.vol_geom())
        else:
            grid = tj.Grid(case.n, case.n, case.nz, 1.0, 1.0, 1.0)
            det = tj.Detector(case.cols, case.rows, 1.0, 1.0)
            angles = np.asarray(case.info["angles_deg"])
            if case.info["kind"] == "parallel":
                geometry = tj.ParallelGeometry(grid, det, angles)
            else:
                geometry = tj.LaminographyGeometry(grid, det, angles, tilt=case.info["tilt"])
            self.scan = tj.Scan(np.ascontiguousarray(case.data.transpose(1, 0, 2)), geometry)
        # Layout of TomoJAX's projections relative to ASTRA's: transposed, maybe columns reversed.
        imported = np.asarray(self.scan.projections[:1])
        self.flip = not np.array_equal(imported[0], case.data[:, 0, :])
        if self.flip:
            assert np.array_equal(imported[0], case.data[:, 0, ::-1])

    def layout(self, y):
        y = np.asarray(y).transpose(1, 0, 2)
        return np.ascontiguousarray(y[:, :, ::-1] if self.flip else y)

    to_lib = layout

    def from_lib(self, y):
        y = np.asarray(y)
        return (y[:, :, ::-1] if self.flip else y).transpose(1, 0, 2)

    def fp(self, x):
        return np.asarray(self.tj.project(self.scan.geometry, x))

    def bp(self, y):
        return np.asarray(self.tj.backproject(self.scan.geometry, y))

    def solve(self, method, iterations=None, weight=None, default=False, relax=None):
        from tomojax.recon import CGLSConfig, FISTAConfig, SIRTConfig

        if method == "fdk":
            cfg, m = None, "fbp"  # FBP on a cone scan is FDK
        elif method == "cgls":
            cfg = CGLSConfig() if default else CGLSConfig(iterations=iterations, tolerance=0.0)
            m = "cgls"
        elif method == "sirt":
            extra = {} if relax is None else {"relaxation": relax}
            cfg = SIRTConfig(lower_bound=0.0) if default else SIRTConfig(iterations=iterations, lower_bound=0.0, **extra)
            m = "sirt"
        elif method == "fista":
            kw = {} if iterations is None else {"iterations": iterations}
            cfg = FISTAConfig(lower_bound=0.0, tv_weight=weight, **kw)
            m = "fista"
        rec = self.tj.reconstruct(self.scan, m, config=cfg)
        vol = np.asarray(rec.volume)
        keep = ("effective_iterations", "termination", "resolved_tv_weight", "effective_tv_weight",
                "early_stop", "residual_recomputations", "relaxation", "acceleration", "placement", "backend")
        return vol, {k: _plain(rec.info[k]) for k in keep if k in rec.info}


def _plain(v):
    try:
        return float(v) if not isinstance(v, (str, bool, type(None))) else v
    except (TypeError, ValueError):
        return str(v)


class Astra:
    def __init__(self, case: Case) -> None:
        import astra

        self.astra, self.case = astra, case
        self.version = astra.__version__
        self.vg = astra.create_vol_geom(case.n, case.n, case.nz)
        self.vg["option"].update(case.vol_geom()["option"])
        self.pg = case.proj_geom()

    def layout(self, y):
        return np.ascontiguousarray(y)

    to_lib = layout

    def from_lib(self, y):
        return y

    def fp(self, x):
        i, y = self.astra.create_sino3d_gpu(np.ascontiguousarray(x, np.float32), self.pg, self.vg)
        self.astra.data3d.delete(i)
        return y

    def bp(self, y):
        i, x = self.astra.create_backprojection3d_gpu(np.ascontiguousarray(y, np.float32), self.pg, self.vg)
        self.astra.data3d.delete(i)
        return x

    def solve(self, method, iterations=1, weight=None, default=False, relax=None):
        a = self.astra
        sid = a.data3d.create("-sino", self.pg, self.data)
        vid = a.data3d.create("-vol", self.vg, 0.0)
        name = {"fdk": "FDK_CUDA", "cgls": "CGLS3D_CUDA", "sirt": "SIRT3D_CUDA"}[method]
        cfg = a.astra_dict(name)
        cfg.update(ProjectionDataId=sid, ReconstructionDataId=vid)
        if method == "sirt":
            cfg["option"] = {"MinConstraint": 0.0}
            if relax is not None:
                cfg["option"]["Relaxation"] = float(relax)
        aid = a.algorithm.create(cfg)
        a.algorithm.run(aid, 1 if method == "fdk" else iterations)
        vol = a.data3d.get(vid)
        a.algorithm.delete(aid)
        a.data3d.delete([sid, vid])
        return vol, {}


class Tigre:
    def __init__(self, case: Case) -> None:
        import tigre
        import tigre.algorithms as algs
        from importlib.metadata import version

        sys.path.insert(0, str(HERE))
        from tigre_geometry import convert

        self.tigre, self.algs, self.case = tigre, algs, case
        self.version = version("tigre")
        self.geo, self.angles = convert(case.vectors, (case.rows, case.cols), case.n, case.voxel)
        if not case.walnut:
            # Circular sims: remove roundoff offsets so FDK sees the centred detector it is.
            g = self.geo
            g.DSO, g.DSD = float(np.mean(g.DSO)), float(np.mean(g.DSD))
            g.offOrigin = np.zeros(3)
            g.offDetector = np.zeros(2)
        self.angles = np.ascontiguousarray(self.angles, np.float32)

    def layout(self, y):
        return np.ascontiguousarray(np.asarray(y).transpose(1, 0, 2))

    to_lib = layout

    def from_lib(self, y):
        return np.asarray(y).transpose(1, 0, 2)

    def fp(self, x):
        return self.tigre.Ax(np.ascontiguousarray(x, np.float32), self.geo, self.angles)

    def bp(self, y):
        return self.tigre.Atb(np.ascontiguousarray(y, np.float32), self.geo, self.angles, "matched")

    def solve(self, method, iterations=1, weight=None, default=False, relax=None):
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            if method == "fdk":
                vol = self.algs.fdk(self.data, self.geo, self.angles)
            elif method == "cgls":
                vol = self.algs.cgls(self.data, self.geo, self.angles, iterations)
            elif method == "sirt":
                kw = {} if relax is None else {"lmbda": float(relax)}
                vol = self.algs.sirt(self.data, self.geo, self.angles, iterations, noneg=True, **kw)
            elif method == "fista":
                vol = self.algs.fista(self.data, self.geo, self.angles, iterations, tvlambda=weight)
        notes = {"stdout": log.getvalue().strip()[-500:]} if log.getvalue().strip() else {}
        return vol, notes


class Leap:
    def __init__(self, case: Case) -> None:
        sys.path.insert(0, str(C / "leap"))
        from leapctype import tomographicModels

        self.case = case
        self.leap = tomographicModels()
        self.version = "git 63c9544"
        v = case.vectors
        du, dv = np.linalg.norm(v[:, 6:9], axis=1), np.linalg.norm(v[:, 9:12], axis=1)
        if case.cone:
            self.leap.set_modularbeam(
                case.views, case.rows, case.cols, float(dv.mean()), float(du.mean()),
                np.ascontiguousarray(v[:, 0:3], np.float32), np.ascontiguousarray(v[:, 3:6], np.float32),
                np.ascontiguousarray(v[:, 9:12] / dv[:, None], np.float32),
                np.ascontiguousarray(v[:, 6:9] / du[:, None], np.float32),
            )
        else:
            raise NotImplementedError("laminography is compared with ASTRA only")
        self.leap.set_volume(case.n, case.n, case.nz, case.voxel, case.voxel)
        self.leap.set_volumeDimensionOrder(1)

    def layout(self, y):
        return np.ascontiguousarray(np.asarray(y).transpose(1, 0, 2), np.float32)

    to_lib = layout

    def from_lib(self, y):
        return np.asarray(y).transpose(1, 0, 2)

    def fp(self, x):
        g = self.leap.allocate_projections()
        self.leap.project(g, np.ascontiguousarray(x, np.float32))
        return g

    def bp(self, y):
        f = self.leap.allocate_volume()
        self.leap.backproject(np.ascontiguousarray(y, np.float32), f)
        return f

    def solve(self, method, iterations=1, weight=None, default=False, relax=None):
        if method == "sirt" and relax is not None:
            raise ValueError("LEAP's SIRT has a fixed relaxation of 0.9")
        f = self.leap.allocate_volume()
        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            if method == "fdk":
                g = self.data.copy()  # FBP filters its input in place unless told otherwise
                self.leap.FBP(g, f, inplace=True)
            elif method == "cgls":
                self.leap.LS(self.data, f, iterations, nonnegativityConstraint=False)
            elif method == "sirt":
                self.leap.SART(self.data, f, iterations, 1, nonnegativityConstraint=True)  # what SIRT calls
        return f, {}


class Cil:
    """CIL 26 with its TIGRE plugin (circular cone) or ASTRA plugin (per-view vectors)."""

    def __init__(self, case: Case) -> None:
        import cil
        from cil.framework import AcquisitionGeometry

        self.case = case
        self.version = cil.__version__
        v = case.vectors
        if case.walnut or not case.cone:
            self.backend = "astra"
            if not case.cone:
                raise NotImplementedError("laminography is compared with ASTRA only")
            unit = lambda w: w / np.linalg.norm(w, axis=1, keepdims=True)
            ag = AcquisitionGeometry.create_Cone3D_Flex(
                source_position_set=v[:, 0:3], detector_position_set=v[:, 3:6],
                detector_direction_x_set=unit(v[:, 6:9]), detector_direction_y_set=unit(v[:, 9:12]),
            )
        else:
            self.backend = "tigre"
            sod, sdd = case.info["sod"], case.info["sdd"]
            ag = AcquisitionGeometry.create_Cone3D(
                source_position=[0, -sod, 0], detector_position=[0, sdd - sod, 0],
            ).set_angles(float(os.environ.get("CIL_SIGN", "1")) * np.asarray(case.info["angles_deg"]), angle_unit="degree")
        du, dv = float(np.linalg.norm(v[0, 6:9])), float(np.linalg.norm(v[0, 9:12]))
        ag.set_panel([case.cols, case.rows], pixel_size=[du, dv])
        # ASTRA's plugin takes (vertical, projection, horizontal), the cases' own layout; TIGRE's takes (angle, vertical, horizontal).
        ag.set_labels(["vertical", "projection", "horizontal"] if self.backend == "astra" else ["angle", "vertical", "horizontal"])
        self.ag = ag
        from cil.framework import ImageGeometry

        self.ig = ImageGeometry(voxel_num_x=case.n, voxel_num_y=case.n, voxel_num_z=case.nz,
                                voxel_size_x=case.voxel, voxel_size_y=case.voxel, voxel_size_z=case.voxel)
        if self.backend == "tigre":
            from cil.plugins.tigre import ProjectionOperator
        else:
            from cil.plugins.astra import ProjectionOperator
        self.A = ProjectionOperator(self.ig, self.ag)

    def layout(self, y):
        y = np.asarray(y) if self.backend == "astra" else np.asarray(y).transpose(1, 0, 2)
        return np.ascontiguousarray(y, np.float32)

    def to_lib(self, y):
        d = self.ag.allocate(None)
        d.fill(self.layout(y))
        return d

    def from_lib(self, y):
        return np.asarray(y) if self.backend == "astra" else np.asarray(y).transpose(1, 0, 2)

    def fp(self, x):
        img = self.ig.allocate(None)
        img.fill(np.ascontiguousarray(x, np.float32))
        return self.A.direct(img).as_array()

    def bp(self, y):
        d = self.ag.allocate(None)
        d.fill(np.ascontiguousarray(y, np.float32))
        return self.A.adjoint(d).as_array()

    def solve(self, method, iterations=1, weight=None, default=False, relax=None):
        from cil.optimisation.algorithms import CGLS, FISTA, SIRT
        from cil.optimisation.functions import IndicatorBox, LeastSquares

        log = io.StringIO()
        with contextlib.redirect_stdout(log):
            if method == "fdk":
                from cil.recon import FDK

                vol = FDK(self.data, self.ig).run(verbose=0)
            elif method == "cgls":
                alg = CGLS(initial=self.ig.allocate(0), operator=self.A, data=self.data, update_objective_interval=0)
                alg.run(iterations, verbose=0)
                vol = alg.solution
            elif method == "sirt":
                alg = SIRT(initial=self.ig.allocate(0), operator=self.A, data=self.data,
                           constraint=IndicatorBox(lower=0), update_objective_interval=0)
                if relax is not None:
                    alg.set_relaxation_parameter(float(relax))
                alg.run(iterations, verbose=0)
                vol = alg.solution
            elif method == "fista":
                # The GPU FGP_TV plugin (CCPi-Regularisation) needs glibc 2.29, which the k11
                # nodes lack; CIL's own TotalVariation proximal runs on the CPU.
                from cil.optimisation.functions import TotalVariation

                f = LeastSquares(self.A, self.data, c=0.5)
                g = weight * TotalVariation(max_iteration=10, lower=0.0, warm_start=True)
                alg = FISTA(initial=self.ig.allocate(0), f=f, g=g, update_objective_interval=0)
                alg.run(iterations, verbose=0)
                vol = alg.solution
        return vol.as_array(), {}


LIBRARIES = {"tomojax": TomoJAX, "astra": Astra, "tigre": Tigre, "leap": Leap, "cil": Cil}


# ----------------------------------------------------------------------------- tasks
def inner(ax, y, x, by) -> dict:
    lhs = float(np.dot(np.ravel(ax).astype("d"), np.ravel(y).astype("d")))
    rhs = float(np.dot(np.ravel(x).astype("d"), np.ravel(by).astype("d")))
    return {"lhs": lhs, "rhs": rhs, "mismatch": abs(lhs - rhs) / max(abs(lhs), abs(rhs))}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("library", choices=sorted(LIBRARIES))
    p.add_argument("case")
    p.add_argument("task", choices=("check", "adjoint", "fdk", "cgls", "sirt", "fista", "default"))
    p.add_argument("--budgets", default="")
    p.add_argument("--weights", default="")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--tag", default="")
    p.add_argument("--save-slices", action="store_true")
    p.add_argument("--cil-sign", default="1")
    p.add_argument("--relax", type=float, default=None)
    p.add_argument("--methods", default="cgls,sirt,fista", help="default task: which methods")
    a = p.parse_args()
    os.environ["CIL_SIGN"] = a.cil_sign
    out_dir = C / "results" / a.case
    out_dir.mkdir(parents=True, exist_ok=True)
    relax_tag = "" if a.relax is None else f"relax{a.relax:g}"
    label = "-".join(filter(None, [a.library, a.task, relax_tag, a.tag]))
    out = out_dir / f"{label}.json"

    mem = GpuMemory()
    t0 = time.perf_counter()
    case = Case(a.case)
    load_s = time.perf_counter() - t0
    t0 = time.perf_counter()
    lib = LIBRARIES[a.library](case)
    init_s = time.perf_counter() - t0
    R = {
        "library": a.library, "version": lib.version, "case": a.case, "task": a.task,
        "host": socket.gethostname(), "gpu": mem.name, "job": os.environ.get("SLURM_JOB_ID"),
        "cpus": os.environ.get("SLURM_CPUS_PER_TASK"), "load_seconds": load_s,
        "init_seconds": init_s, "baseline_gib": mem.baseline / 2**30, "rows": [], "relax": a.relax,
    }
    if a.library == "cil":
        R["backend"] = lib.backend

    def write():
        out.write_text(json.dumps(R, indent=1) + "\n")

    mask = None if case.walnut else case.fov_mask()
    walnut = None
    if case.walnut:
        import astra

        vg = astra.create_vol_geom(case.n, case.n, case.nz)
        vg["option"].update(case.vol_geom()["option"])
        truth = np.asarray(case.truth)
        support = truth > 0.1 * float(np.percentile(truth, 99.9))

        def residual(vol, pg, target):
            i, y = astra.create_sino3d_gpu(np.ascontiguousarray(vol, np.float32), pg, vg)
            astra.data3d.delete(i)
            return rel(y, target)

        def walnut(vol):
            out = {"error": rel(vol, truth), "error_walnut": rel(vol, truth, support),
                   "fit_residual": residual(vol, case.proj_geom(), case.data)}
            if case.held is not None:
                out["held_residual"] = residual(vol, case.proj_geom(case.held_vectors), case.held)
            return out

    def score(vol) -> dict:
        if walnut is not None:
            return walnut(vol)
        return chunked_rel(vol, case.truth, mask)

    if a.task == "check":
        truth = np.ascontiguousarray(case.truth, np.float32)
        clean = np.load(case.dir / "clean.npy") if (case.dir / "clean.npy").exists() else case.data
        y = lib.from_lib(lib.fp(truth))
        R["fp_vs_exact"] = rel(y, clean)
        R["fp_corr"] = float(np.corrcoef(np.ravel(y)[::7], np.ravel(clean)[::7])[0, 1])
        print(label, "FP vs exact", R["fp_vs_exact"], "corr", R["fp_corr"], flush=True)
        write()
        return

    if a.task == "adjoint":
        rng = np.random.default_rng(42)
        shape = (case.nz, case.n, case.n)
        for i in range(4):
            draw = rng.random if i == 0 else rng.standard_normal
            x = draw(shape, dtype=np.float32)
            y = lib.layout(draw(case.data.shape, dtype=np.float32))
            ax = lib.fp(x)
            by = lib.bp(y)
            row = inner(ax, y, x, by)
            row["probe"] = "positive" if i == 0 else "gaussian"
            R["rows"].append(row)
            print(label, row, flush=True)
            write()
        return

    lib.data = lib.to_lib(case.data)
    if a.task == "fdk":
        for rep in range(a.repeats + 1):
            with mem.window():
                t = time.perf_counter()
                vol, notes = lib.solve("fdk")
                vol = np.asarray(vol)
                t = time.perf_counter() - t
            row = {"call": rep, "cold": rep == 0, "seconds": t, "gpu_peak_gib": mem.peak_gib()} | notes
            row |= score(vol)
            R["rows"].append(row)
            print(label, row, flush=True)
            write()
        if a.save_slices:
            np.save(out_dir / f"{label}-slice.npy", vol[vol.shape[0] // 2])
        return

    budgets = [int(b) for b in a.budgets.split(",") if b]
    tokens = [w for w in a.weights.split(",") if w] or ["auto"]
    if any(t.startswith("x") for t in tokens):
        with mem.window():
            t = time.perf_counter()
            vol, notes = lib.solve("fista")
            t = time.perf_counter() - t
        auto = notes["resolved_tv_weight"]
        row = {"iterations": notes.get("effective_iterations"), "weight": auto, "factor": "auto",
               "seconds_cold": t, "gpu_peak_gib": mem.peak_gib()} | notes | score(vol)
        R["auto"] = row
        print(label, "auto", row, flush=True)
        write()
    weights = [None if t == "auto" else auto * float(t[1:]) if t.startswith("x") else float(t) for t in tokens]
    if a.task == "default":
        method_list = [(m, None) for m in a.methods.split(",")] if not budgets else []
        for rep in range(a.repeats + 1):
            for method, _ in method_list:
                with mem.window():
                    t = time.perf_counter()
                    vol, notes = lib.solve(method, default=True)
                    t = time.perf_counter() - t
                row = {"method": method, "call": rep, "cold": rep == 0, "seconds": t,
                       "gpu_peak_gib": mem.peak_gib()} | notes | score(vol)
                R["rows"].append(row)
                print(label, row, flush=True)
                write()
        return

    # Iterative budgets: one untimed warm-up, then each budget a separate solve from zero.
    with mem.window():
        t = time.perf_counter()
        lib.solve(a.task, iterations=1, weight=weights[0], relax=a.relax)
        R["warmup_seconds"] = time.perf_counter() - t
    for w in weights:
        for k in budgets:
            for rep in range(a.repeats):
                with mem.window():
                    t = time.perf_counter()
                    vol, notes = lib.solve(a.task, iterations=k, weight=w, relax=a.relax)
                    vol = np.asarray(vol)
                    t = time.perf_counter() - t
                row = {"iterations": k, "weight": w, "relax": a.relax, "rep": rep, "seconds": t,
                       "gpu_peak_gib": mem.peak_gib()} | notes
                if rep == 0:
                    row |= score(vol)
                    if a.save_slices:
                        np.save(out_dir / f"{label}-{k}-{w}-slice.npy", vol[vol.shape[0] // 2])
                R["rows"].append(row)
                print(label, row, flush=True)
                write()


if __name__ == "__main__":
    main()
