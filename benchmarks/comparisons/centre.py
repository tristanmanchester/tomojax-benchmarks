"""Axial centre finding: TomoJAX's direct fit against Vo's method (Algotom, TomoPy).

    centre.py stress-make           # 80 held-out stress scans -> data/centre-stress.npz (tj env)
    centre.py stress-tomojax        # TomoJAX tj.align(fit="center") on them (tj env)
    centre.py stress-algotom        # Algotom find_center_vo, defaults and a full-range search
    centre.py stress-tomopy         # TomoPy find_center_vo (tomography module env)
    centre.py diad-make NAME...     # corrected 32-row bands of DIAD scans -> data/diad/NAME.npy
    centre.py diad-run NAME...      # TomoJAX + Algotom on the bands, uncropped and +-240-column crops
    centre.py diad-tomopy NAME...   # TomoPy on the same bands

Centres are in TomoJAX's convention: detector-u displacement of the axis from the detector
midpoint in pixels, px = (ncols - 1) / 2 - column. For the stress scans the truth is known;
cropping 240 columns from one edge of a real band moves the axis by exactly +-120 px.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

C = Path(os.environ["C"])
W = Path(os.environ["W"])
OUT = C / "results" / "centre"
OUT.mkdir(parents=True, exist_ok=True)
NEXUS = os.environ["NEXUS"]
ROWS = slice(1064, 1096)
CROPS = {"full": slice(None), "left240": slice(240, None), "right240": slice(None, -240)}


def px(col: float, ncols: int) -> float:
    return (ncols - 1) / 2 - col


def save(name: str, rows: list) -> None:
    (OUT / f"{name}.json").write_text(json.dumps(rows, indent=1))


VARIANT = "combined"


def npz():
    return C / "data" / ("centre-stress.npz" if VARIANT == "combined" else f"centre-stress-{VARIANT}.npz")


def tag(name):
    return name if VARIANT == "combined" else f"{name}-{VARIANT}"


def stress_make() -> None:
    from stress import make

    rng = np.random.default_rng(2027)  # the held-out set of notes/astra-centre.md
    cases = [("combined", rng.uniform(-150, 150), int(rng.integers(2**31))) for _ in range(80)]
    obs, truths, seeds = [], [], []
    for kind, c, seed in cases:
        scan = make(VARIANT, c, seed)
        obs.append(np.asarray(scan.projections))
        truths.append(c)
        seeds.append(seed)
        angles = np.asarray(scan.geometry.angles)
    np.savez(npz(), obs=np.stack(obs), truth=truths, seed=seeds, angles=angles)


def stress_load():
    z = np.load(npz())
    return z["obs"], z["truth"], z["angles"]


def stress_tomojax() -> None:
    import tomojax as tj
    from stress import make

    z = np.load(npz())
    rows = []
    for i, (c, seed) in enumerate(zip(z["truth"], z["seed"])):
        scan = make(VARIANT, float(c), int(seed))
        t = time.perf_counter()
        fit = tj.align(scan, fit="center")
        dt = time.perf_counter() - t
        est = fit.info["calibration"]["center"]["change"]
        rows.append({"i": i, "truth": float(c), "estimate": float(est), "error": float(est - c), "seconds": dt})
        print(rows[-1], flush=True)
    save(tag("stress-tomojax"), rows)


def algotom_vo(sino, ncols, wide):
    from algotom.prep.calculation import find_center_vo

    kw = {}
    if wide:  # admissible range of the stress suite: |c| <= 152 px
        kw = {"start": (ncols - 1) / 2 - 152, "stop": (ncols - 1) / 2 + 152}
    return find_center_vo(sino, **kw)


def stress_algotom() -> None:
    obs, truth, _ = stress_load()
    rows = []
    for i, c in enumerate(truth):
        sino = obs[i][:, obs.shape[2] // 2, :]
        n = sino.shape[1]
        row = {"i": i, "truth": float(c)}
        for mode, wide in (("default", False), ("wide", True)):
            t = time.perf_counter()
            col = algotom_vo(sino, n, wide)
            row[mode] = {"estimate": px(col, n), "error": px(col, n) - float(c), "seconds": time.perf_counter() - t}
        rows.append(row)
        print(row, flush=True)
    save(tag("stress-algotom"), rows)


def stress_tomopy() -> None:
    import tomopy

    obs, truth, _ = stress_load()
    rows = []
    for i, c in enumerate(truth):
        tomo = np.ascontiguousarray(obs[i])
        n = tomo.shape[2]
        row = {"i": i, "truth": float(c), "tomopy": tomopy.__version__}
        for mode, kw in (("default", {}), ("wide", {"smin": -152, "smax": 152})):
            t = time.perf_counter()
            col = float(tomopy.find_center_vo(tomo, ind=tomo.shape[1] // 2, **kw))
            row[mode] = {"estimate": px(col, n), "error": px(col, n) - float(c), "seconds": time.perf_counter() - t}
        rows.append(row)
        print(row, flush=True)
    save(tag("stress-tomopy"), rows)


def diad_make(names) -> None:
    import h5py
    import tomojax as tj

    (C / "data/diad").mkdir(parents=True, exist_ok=True)
    for name in names:
        target = C / "data/diad" / f"{name}.npz"
        if target.exists():
            continue
        t = time.perf_counter()
        frames = diad_frames(name)
        angles = np.asarray(frames.geometry.angles)
        proj = np.asarray(frames.corrected().held().projections, np.float32)
        np.savez(target, proj=proj, angles=np.asarray(angles, np.float64))
        print(name, proj.shape, f"{time.perf_counter() - t:.1f} s", flush=True)


def diad_frames(name):
    import h5py
    import tomojax as tj

    with h5py.File(f"{NEXUS}/{name}.nxs") as h:
        key = h["/entry/tomo_entry/instrument/detector/image_key"][()]
        angles = h["/entry/imaging/gts_theta"][()][key == 0]
        link = h.get("/entry/imaging/data", getlink=True)
    with h5py.File(Path(NEXUS) / link.filename) as h:
        _, nv, nu = h[link.path].shape
    d = tj.Detector(nu, nv, 0.54, 0.54)
    return tj.load_frames(f"{NEXUS}/{name}.nxs", angles=angles, detector=d).cropped(ROWS, slice(None))


def diad_run(names) -> None:
    from dataclasses import replace

    import tomojax as tj

    for name in names:
        z = np.load(C / "data/diad" / f"{name}.npz")
        proj, angles = z["proj"], z["angles"]
        frames = diad_frames(name)
        rows = {"scan": name, "views": int(proj.shape[0]), "angles_span": float(np.ptp(angles))}
        for crop, cols in CROPS.items():
            sub = np.ascontiguousarray(proj[:, :, cols])
            n = sub.shape[2]
            geom = frames.cropped(slice(None), cols).geometry
            d = geom.detector
            geom = replace(geom, detector=replace(d, center=(0, d.center[1])))
            scan = tj.Scan(sub, geom, view_positions=frames.view_positions)
            t = time.perf_counter()
            fit = tj.align(scan, fit="center")
            r = {"tomojax": fit.scan.detector.center[0] / d.du, "tomojax_seconds": time.perf_counter() - t}
            # Vo works on one 180-degree sinogram: the central row of the band, views within the first half-turn.
            sino = sub[:, sub.shape[1] // 2, :]
            span = np.abs(angles - angles[0]) <= 180.0 + 1e-6
            sino = sino[span]
            for mode, kw in (("default", {}), ("wide", {"start": 0.25 * n, "stop": 0.75 * n})):
                from algotom.prep.calculation import find_center_vo

                t = time.perf_counter()
                col = find_center_vo(sino, **kw)
                r[f"algotom_{mode}"] = px(col, n)
                r[f"algotom_{mode}_seconds"] = time.perf_counter() - t
            rows[crop] = r
            print(name, crop, r, flush=True)
        save(f"diad-{name}", rows)


def diad_tomopy(names) -> None:
    import tomopy

    for name in names:
        z = np.load(C / "data/diad" / f"{name}.npz")
        proj, angles = z["proj"], z["angles"]
        span = np.abs(angles - angles[0]) <= 180.0 + 1e-6
        rows = {"scan": name, "tomopy": tomopy.__version__}
        for crop, cols in CROPS.items():
            sub = np.ascontiguousarray(proj[span][:, :, cols])
            n = sub.shape[2]
            r = {}
            for mode, kw in (("default", {}), ("wide", {"smin": -0.25 * n, "smax": 0.25 * n})):
                t = time.perf_counter()
                col = float(tomopy.find_center_vo(sub, ind=sub.shape[1] // 2, **kw))
                r[f"tomopy_{mode}"] = px(col, n)
                r[f"tomopy_{mode}_seconds"] = time.perf_counter() - t
            rows[crop] = r
            print(name, crop, r, flush=True)
        save(f"diad-tomopy-{name}", rows)


if __name__ == "__main__":
    cmd, names = sys.argv[1], sys.argv[2:]
    if names and names[0].startswith("--variant="):
        VARIANT = names.pop(0).split("=", 1)[1]
    {"stress-make": lambda: stress_make(), "stress-tomojax": lambda: stress_tomojax(),
     "stress-algotom": lambda: stress_algotom(), "stress-tomopy": lambda: stress_tomopy(),
     "diad-make": lambda: diad_make(names), "diad-run": lambda: diad_run(names),
     "diad-tomopy": lambda: diad_tomopy(names)}[cmd]()
