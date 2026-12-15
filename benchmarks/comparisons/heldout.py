"""Held-out axial-centre test set: independent forward models, real detector defects.

    heldout.py sources              # real flats/darks and stripe patterns -> heldout/sources (tj env)
    heldout.py plan                 # draw every scan's settings from one seed -> heldout/plan.json
    heldout.py make [IDS...]        # render, add real defects, correct -> heldout/scans/ID.npz
    heldout.py manifest             # truths, settings, sources, sha256 of every file -> heldout/manifest.json

Nothing here calls a centre finder. Each scan is a parallel-beam band of 8 rows rendered by one
of five forward models, none of them the method under test:

- ``analytic``: exact chord lengths through ellipsoids (CuPy), 3 x 3 sub-rays per pixel;
- ``astra``: ASTRA 2.5 ``parallel3d_vec`` projection of a voxel phantom on a 2x finer grid;
- ``tigre``: TIGRE 3.3 parallel projection (interpolated) of a voxel phantom on a 2x finer grid;
- ``tomojax``: TomoJAX's own projector of a voxel phantom on a 2x finer grid (one source of five);
- ``gvxr``: gVXR 2.0 polygon meshes with tabulated materials and a five-bin spectrum (beam hardening).

Fine-grid models are binned 2 x 2 to the detector. Defects come from real detectors, not from a
pattern written for any method: each view is lit by real flat frames of a DIAD or APS scan
(interpolated between the scan's own pre- and post-flat sets, so real beam drift and frame-to-frame
fluctuation carry over), real dark frames are added, counts are Poisson, and the result is
corrected the standard way with mean flats and darks. Most scans also carry the residual stripe
pattern measured on real corrected DIAD or APS sinograms, which is what leaves rings in practice.

Centre convention (as centre.py): the axis sits at detector column (n - 1) / 2 - c, so c is the
axis displacement from the detector midpoint in pixels. Every untruncated scan is checked by the
projected centre of mass, whose sinusoid is centred exactly on the axis.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

C = Path(os.environ["C"])
H = Path(os.environ.get("HELDOUT", C / "heldout"))
SRC = C / "heldout" / "sources"
NEXUS = Path(os.environ["NEXUS"])
DIAD_FLATS = ["k11-52544", "k11-52557", "k11-52567", "k11-52605", "k11-52619", "k11-52625"]
DIAD_BANDS = [(300, 308), (700, 708), (1076, 1084), (1500, 1508), (1850, 1858)]
SEED = 20261207
ROWS = 8


# --------------------------------------------------------------------------- real sources
def sources() -> None:
    import h5py

    out = SRC
    out.mkdir(parents=True, exist_ok=True)
    for name in DIAD_FLATS:
        target = out / f"{name}.npz"
        if target.exists():
            continue
        with h5py.File(NEXUS / f"{name}.nxs") as h:
            key = h["/entry/tomo_entry/instrument/detector/image_key"][()]
            link = h.get("/entry/imaging/data", getlink=True)
        first, last = np.flatnonzero(key == 0)[[0, -1]]
        idx = {"pre_flat": np.flatnonzero((key == 1) & (np.arange(len(key)) < first)),
               "post_flat": np.flatnonzero((key == 1) & (np.arange(len(key)) > last)),
               "dark": np.flatnonzero(key == 2)}
        arrays = {}
        with h5py.File(NEXUS / link.filename) as g:
            d = g[link.path]
            for label, frames in idx.items():
                stack = np.stack([d[int(i)] for i in frames])  # whole frames: one chunk each
                for b, (r0, r1) in enumerate(DIAD_BANDS):
                    arrays[f"{label}_{b}"] = stack[:, r0:r1].astype(np.float32)
        np.savez(target, **arrays)
        print(name, {k: v.shape for k, v in list(arrays.items())[:3]}, flush=True)
    # Stripe patterns left on real corrected sinograms (rows 1064:1096 of 22 DIAD scans):
    # the view median, high-passed across columns with a 31-pixel running median.
    target = out / "stripes-diad.npz"
    if not target.exists():
        from scipy.ndimage import median_filter

        stripes = {}
        for f in sorted((C / "data/diad").glob("k11-*.npz")):
            proj = np.load(f)["proj"]
            m = np.median(proj, axis=0)  # (32, cols)
            stripes[f.stem] = (m - median_filter(m, size=(1, 31), mode="nearest")).astype(np.float32)
            print("stripes", f.stem, float(np.std(stripes[f.stem])), flush=True)
        np.savez(target, **stripes)
    target = out / "aps.npz"
    if not target.exists() and (out / "aps-test_data.h5").exists():
        from scipy.ndimage import median_filter

        with h5py.File(out / "aps-test_data.h5") as h:
            data = h["exchange/data"][()].astype(np.float32)
            white = h["exchange/data_white"][()].astype(np.float32)
            dark = h["exchange/data_dark"][()].astype(np.float32)
        corr = -np.log(np.maximum(data - dark.mean(0), 1) / np.maximum(white.mean(0) - dark.mean(0), 1))
        m = np.median(corr, axis=0)
        stripe = m - median_filter(m, size=(1, 31), mode="nearest")
        np.savez(target, flat=white, dark=dark, stripe=stripe.astype(np.float32))
        print("aps", white.shape, dark.shape, float(np.std(stripe)), flush=True)


# --------------------------------------------------------------------------- plan
MODELS = {
    "analytic": ["capillary"],
    "astra": ["foam", "fibres"],
    "tigre": ["rock", "foam"],
    "tomojax": ["fibres", "rock"],
    "gvxr": ["meshes"],
}
PER_MODEL = int(os.environ.get("PER_MODEL", 24))


def plan() -> None:
    rng = np.random.default_rng(SEED)
    scans = []
    for model, families in MODELS.items():
        for k in range(PER_MODEL):
            n = int(rng.choice([512, 1024, 2048], p=[0.4, 0.4, 0.2]))
            if model == "gvxr" and n == 2048:
                n = 1024
            turn = str(rng.choice(["half-inclusive", "half-exclusive", "full"], p=[0.35, 0.35, 0.3]))
            views = int(rng.choice([180, 360, 900, 1800] if turn != "full" else [360, 720, 1800, 3600]))
            if turn == "half-inclusive":
                views += 1
            c = float(rng.uniform(-0.45, 0.45) * n)
            if model == "tigre":
                c = round(4 * c) / 4  # TIGRE scans shift the detector by whole quarter pixels
            truncated = bool(rng.random() < 0.25)
            room = n / 2 - abs(c)
            ecc = float(rng.uniform(0, 0.08) * n)  # sample centre off the axis
            if truncated:
                radius = float(rng.uniform(room + 0.05 * n, room + 0.4 * n))
                ecc = min(ecc, 0.5 * radius)
            else:
                radius = float(rng.uniform(0.35, 0.92) * max(room - ecc - 6, 8))
            if radius < 12:
                radius, ecc = 12.0, 0.0
            flats = str(rng.choice(DIAD_FLATS + ["aps"], p=[0.13] * 6 + [0.22])) if n <= 1536 else str(rng.choice(DIAD_FLATS))
            scans.append({
                "id": f"{model}-{k:02d}", "model": model, "family": str(rng.choice(families)),
                "n": n, "rows": ROWS, "turn": turn, "views": views, "center_px": c,
                "truncated": truncated or radius + ecc > room, "radius_px": radius, "eccentricity_px": ecc,
                "eccentric_angle_deg": float(rng.uniform(0, 360)),
                "photons": float(rng.choice([3e3, 1e4, 3e4])), "peak": float(rng.choice([0.4, 1.2, 2.5])),
                "flats": flats, "band": int(rng.integers(len(DIAD_BANDS))) if flats != "aps" else 0,
                "column0": None, "stripes": bool(rng.random() < 0.7),
                "seed": int(rng.integers(2**31)),
            })
    H.mkdir(parents=True, exist_ok=True)
    (H / "plan.json").write_text(json.dumps(scans, indent=1))
    print(len(scans), "scans planned", flush=True)


def angles_of(s) -> np.ndarray:
    if s["turn"] == "half-inclusive":
        return np.linspace(0, 180, s["views"])
    if s["turn"] == "half-exclusive":
        return np.linspace(0, 180, s["views"], endpoint=False)
    return np.linspace(0, 360, s["views"], endpoint=False)


# --------------------------------------------------------------------------- phantoms
def object_centre(s) -> np.ndarray:
    a = np.deg2rad(s["eccentric_angle_deg"])
    return np.array([s["eccentricity_px"] * np.cos(a), s["eccentricity_px"] * np.sin(a)])


def ellipsoid_scene(s, rng) -> list[tuple]:
    """Capillary (thick wall) with packed grains of two materials; extends past the band in z."""
    from phantom import rotation

    R = s["radius_px"]
    cx, cy = object_centre(s)
    h = 40.0  # half-height in pixels, longer than the 8-row band
    out = [(0.25, (cx, cy, 0), (R, R, h * 4), rotation(0)), (-0.25, (cx, cy, 0), (0.86 * R, 0.86 * R, h * 4), rotation(0))]
    for _ in range(int(np.clip((R / 12) ** 2 * 0.9, 20, 900))):
        rr = rng.uniform(0.03, 0.12) * R
        p = rng.uniform(-1, 1, 2) * 0.8 * R
        if np.hypot(*p) > 0.82 * R - rr:
            continue
        z = rng.uniform(-8, 8)
        out.append((float(rng.choice([1.0, 0.55, 1.6])), (cx + p[0], cy + p[1], z),
                    (rr, rr * rng.uniform(0.6, 1.0), rr * rng.uniform(0.6, 1.4)), rotation(rng.uniform(0, 180), rng.uniform(-30, 30))))
    return out


def voxel_phantom(s, rng, fine: float = 0.5):
    """(nz, ny, nx) float32 on a grid of pitch ``fine`` px covering the whole object, and its x/y low corner."""
    import cupy as cp

    R = s["radius_px"]
    cx, cy = object_centre(s)
    half = R + np.hypot(cx, cy) + 4
    m = int(np.ceil(2 * half / fine))
    nz = 2 * ROWS + 4  # 2 rows of margin above and below the band, in fine voxels
    low = -m * fine / 2
    xs = low + (cp.arange(m) + 0.5) * fine
    X, Y = xs[None, :], xs[:, None]
    zs = (cp.arange(nz) - nz / 2 + 0.5) * fine
    vol = cp.zeros((nz, m, m), cp.float32)
    disk = ((X - cx) ** 2 + (Y - cy) ** 2) <= R * R
    fam = s["family"]
    if fam == "foam":
        vol[:] = cp.where(disk, 1.0, 0.0)[None]
        for _ in range(int(np.clip((R / 10) ** 2, 30, 3000))):
            r = rng.uniform(0.01, 0.09) * R + 1
            p = rng.uniform(-1, 1, 2) * R
            if np.hypot(*p) > R - 0.5 * r:
                continue
            z = rng.uniform(-6, 6)
            i0, i1 = max(int((cy + p[1] - r - low) / fine), 0), min(int((cy + p[1] + r - low) / fine) + 1, m)
            j0, j1 = max(int((cx + p[0] - r - low) / fine), 0), min(int((cx + p[0] + r - low) / fine) + 1, m)
            if i1 <= i0 or j1 <= j0:
                continue
            sub = ((xs[j0:j1][None, None, :] - cx - p[0]) ** 2 + (xs[i0:i1][None, :, None] - cy - p[1]) ** 2
                   + (zs[:, None, None] - z) ** 2) <= r * r
            vol[:, i0:i1, j0:j1] = cp.where(sub, float(rng.choice([0.0, 0.0, 0.3])), vol[:, i0:i1, j0:j1])
    elif fam == "fibres":
        vol[:] = cp.where(disk, 0.35, 0.0)[None]
        fibres = []
        for _ in range(int(np.clip(R / 3, 15, 600))):
            p = rng.uniform(-1, 1, 3) * np.array([R, R, 4])
            if np.hypot(p[0], p[1]) > R:
                continue
            d = rng.normal(size=3)
            d[2] *= 0.15
            fibres.append((rng.uniform(1.0, 5.0), p, d / np.linalg.norm(d), float(rng.choice([1.0, 1.0, 2.2]))))
        for k in range(nz):
            plane = vol[k]
            for r, p, d, mu in fibres:
                qx, qy, qz = X - cx - p[0], Y - cy - p[1], float(zs[k]) - p[2]
                along = qx * d[0] + qy * d[1] + qz * d[2]
                dist2 = qx * qx + qy * qy + qz * qz - along * along
                plane = cp.where((dist2 <= r * r) & disk, mu, plane)
            vol[k] = plane
    elif fam == "rock":
        seeds = np.column_stack([rng.uniform(-1, 1, (int(np.clip((R / 14) ** 2, 40, 1500)), 2)) * R,
                                 rng.uniform(-8, 8, int(np.clip((R / 14) ** 2, 40, 1500)))])
        phase = cp.asarray(rng.choice([0.6, 0.9, 1.3, 2.0, 0.05], size=len(seeds), p=[0.3, 0.3, 0.2, 0.1, 0.1]), cp.float32)
        sd = cp.asarray(seeds)
        for k in range(nz):
            best = cp.full((m, m), cp.inf, cp.float32)
            lab = cp.zeros((m, m), cp.int32)
            for i in range(len(seeds)):
                d2 = (X - cx - sd[i, 0]) ** 2 + (Y - cy - sd[i, 1]) ** 2 + (zs[k] - sd[i, 2]) ** 2
                better = d2 < best
                best = cp.where(better, d2, best)
                lab = cp.where(better, i, lab)
            wobble = 1 + 0.06 * cp.sin(5 * cp.arctan2(Y - cy, X - cx))
            inside = ((X - cx) ** 2 + (Y - cy) ** 2) <= (R * wobble) ** 2
            vol[k] = cp.where(inside, phase[lab], 0.0)
    else:
        raise ValueError(fam)
    return vol, low, m


def bin2(a: np.ndarray) -> np.ndarray:
    """(views, 2 rows, 2 cols) -> (views, rows, cols) by area averaging."""
    v, r, c = a.shape
    return a.reshape(v, r // 2, 2, c // 2, 2).mean(axis=(2, 4))


# --------------------------------------------------------------------------- forward models
_CHORDS = r"""
extern "C" __global__ void chords(const double* ell, int ne, const double* cs, const double* sn,
    int nv, int rows, int n, int sub, double c, float* out) {
  long idx = blockDim.x * (long)blockIdx.x + threadIdx.x;
  long total = (long)nv * rows * n;
  if (idx >= total) return;
  int j = idx % n; int r = (idx / n) % rows; long k = idx / ((long)n * rows);
  double ux = cs[k], uy = -sn[k], rx = sn[k], ry = cs[k];
  double acc = 0;
  for (int a = 0; a < sub; ++a) for (int b = 0; b < sub; ++b) {
    double s = j - (n - 1) / 2.0 + c + ((a + 0.5) / sub - 0.5);
    double z = r - (rows - 1) / 2.0 + ((b + 0.5) / sub - 0.5);
    double o0 = s * ux, o1 = s * uy, o2 = z;
    for (int e = 0; e < ne; ++e) {
      const double* p = ell + 11 * e;  // mu, centre xyz, metric m00 m01 m02 m11 m12 m22, reach
      if (fabs(o2 - p[3]) > p[10]) continue;
      if (fabs((p[1] - o0) * ry - (p[2] - o1) * rx) > p[10]) continue;
      double d0 = o0 - p[1], d1 = o1 - p[2], d2 = o2 - p[3];
      double mr0 = p[4] * rx + p[5] * ry, mr1 = p[5] * rx + p[7] * ry, mr2 = p[6] * rx + p[8] * ry;
      double md0 = p[4] * d0 + p[5] * d1 + p[6] * d2, md1 = p[5] * d0 + p[7] * d1 + p[8] * d2;
      double md2 = p[6] * d0 + p[8] * d1 + p[9] * d2;
      double A = rx * mr0 + ry * mr1;
      double B = d0 * mr0 + d1 * mr1 + d2 * mr2;
      double Cc = d0 * md0 + d1 * md1 + d2 * md2 - 1;
      double disc = B * B - A * Cc;
      if (disc > 0) acc += p[0] * 2 * sqrt(disc) / A;
    }
  }
  out[idx] = (float)(acc / (sub * sub));
}
"""


def render_analytic(s, rng):
    """Exact chords through ellipsoids, 3 x 3 rays per pixel, one fused CUDA kernel (float64)."""
    import cupy as cp

    rows = []
    for mu, c, axes, rot in ellipsoid_scene(s, rng):
        m = rot @ np.diag(1 / np.asarray(axes, float) ** 2) @ rot.T
        rows.append([mu, *c, m[0, 0], m[0, 1], m[0, 2], m[1, 1], m[1, 2], m[2, 2], max(axes)])
    ell = cp.asarray(np.asarray(rows, np.float64))
    th = np.deg2rad(angles_of(s))
    n, views = s["n"], len(th)
    out = cp.empty((views, ROWS, n), cp.float32)
    kernel = cp.RawKernel(_CHORDS, "chords")
    total = views * ROWS * n
    kernel(((total + 255) // 256,), (256,), (ell, np.int32(len(rows)), cp.asarray(np.cos(th)), cp.asarray(np.sin(th)),
                                           np.int32(views), np.int32(ROWS), np.int32(n), np.int32(3),
                                           np.float64(s["center_px"]), out))
    return out.get()


def vectors_fine(s, fine=0.5):
    th = np.deg2rad(angles_of(s))
    vec = np.zeros((len(th), 12))
    for k, t in enumerate(th):
        uhat = np.array([np.cos(t), -np.sin(t), 0.0])
        ray = np.array([np.sin(t), np.cos(t), 0.0])
        vec[k, 0:3] = ray
        vec[k, 3:6] = s["center_px"] * uhat
        vec[k, 6:9] = uhat * fine
        vec[k, 9:12] = [0, 0, fine]
    return vec


def render_astra(s, rng):
    import astra

    vol, low, m = voxel_phantom(s, rng)
    vol = vol.get()
    nz = vol.shape[0]
    vg = astra.create_vol_geom(m, m, nz, low, -low, low, -low, -nz * 0.25, nz * 0.25)
    pg = astra.create_proj_geom("parallel3d_vec", 2 * ROWS, 2 * s["n"], vectors_fine(s))
    pid, proj = astra.create_sino3d_gpu(vol, pg, vg)
    astra.data3d.delete(pid)
    proj = proj.transpose(1, 0, 2) * 0.5  # voxel units of 0.5 px -> line integrals per native px
    return bin2(proj.astype(np.float32))


def render_tigre(s, rng):
    """TIGRE's parallel-beam offDetector misplaces the axis, so render on a wider detector centred
    on the axis at quarter-pixel pitch and crop the n-pixel window displaced by center_px."""
    import tigre

    vol, low, m = voxel_phantom(s, rng)
    vol = np.ascontiguousarray(vol.get())
    nz, n = vol.shape[0], s["n"]
    k = int(round(4 * s["center_px"]))
    assert abs(k / 4 - s["center_px"]) < 1e-9, s["center_px"]
    wide = 4 * n + 2 * abs(k)
    geo = tigre.geometry(mode="parallel", nVoxel=np.array([nz, m, m]))
    geo.dVoxel = np.array([0.5, 0.5, 0.5])
    geo.sVoxel = geo.nVoxel * geo.dVoxel
    geo.nDetector = np.array([2 * ROWS, wide])
    geo.dDetector = np.array([0.5, 0.25])
    geo.sDetector = geo.nDetector * geo.dDetector
    geo.offOrigin = np.array([0.0, 0.0, 0.0])
    geo.offDetector = np.array([0.0, 0.0])
    geo.accuracy = 0.25
    proj = np.asarray(tigre.Ax(vol, geo, np.deg2rad(angles_of(s)).astype(np.float32), os.environ.get("TIGRE_MODE", "Siddon")), np.float32)
    a = abs(k) + int(os.environ.get("TIGRE_SIGN", "1")) * k
    proj = proj[:, :, a : a + 4 * n]
    return proj.reshape(len(proj), ROWS, 2, n, 4).mean(axis=(2, 4))


def render_tomojax(s, rng):
    import jax.numpy as jnp
    import tomojax as tj

    vol, low, m = voxel_phantom(s, rng)
    nz = vol.shape[0]
    grid = tj.Grid(m, m, nz, 0.5, 0.5, 0.5)
    det = tj.Detector(2 * s["n"], 2 * ROWS, 0.5, 0.5, center=(float(os.environ.get("TJ_SIGN", "1")) * s["center_px"], 0.0))
    geo = tj.ParallelGeometry(grid, det, angles_of(s))
    P = tj.Projector(geo)
    proj = np.asarray(P(jnp.asarray(vol.get())))
    return bin2(proj.astype(np.float32))


GV_MATERIALS = [("Al", 2.70), ("SiO2", 2.20), ("Fe", 7.87), ("C5H8O2", 1.18), ("H2O", 1.00), ("Ti", 4.51)]
GV_ENERGIES = np.array([30, 45, 60, 80, 100])
GV_FRACTIONS = np.array([0.10, 0.25, 0.30, 0.22, 0.13])


_GV_CONTEXT, _GV_CALLS = False, 0


def render_gvxr(s, rng):
    from gvxrPython3 import gvxr

    n, sub = s["n"], int(os.environ.get("GV_SUB", "3"))
    pitch = 0.01  # mm per native pixel
    R = s["radius_px"] * pitch
    cx, cy = object_centre(s) * pitch
    global _GV_CONTEXT, _GV_CALLS
    if not _GV_CONTEXT:  # one context per process; gVXR keeps state across destroy()
        gvxr.createNewContext("EGL")
        _GV_CONTEXT = True
    _GV_CALLS += 1
    tag = f"r{_GV_CALLS}-"
    if True:
        gvxr.useParallelBeam()
        gvxr.disablePoissonNoise()
        gvxr.setDetectorNumberOfPixels(n * sub, ROWS * sub)
        gvxr.setDetectorPixelSize(pitch / sub, pitch / sub, "mm")
        gvxr.resetBeamSpectrum()
        mono = os.environ.get("GV_MONO") == "1"  # diagnostics only: one 60 keV bin
        for e, f in zip([60] if mono else GV_ENERGIES, [1.0] if mono else GV_FRACTIONS, strict=True):
            gvxr.addEnergyBinToSpectrum(float(e), "keV", float(1e5 * f))
        # Flat field: the same beam past a tiny cube far outside the field (gVXR renders no empty scene).
        gvxr.setSourcePosition(0.0, -100.0, 0.0, "mm")
        gvxr.setDetectorPosition(0.0, 100.0, 0.0, "mm")
        gvxr.setDetectorUpVector(0, 0, 1)
        gvxr.makeCube(tag + "probe", 0.01, "mm")
        gvxr.translateNode(tag + "probe", 1000.0, 0.0, 0.0, "mm")
        gvxr.setCompound(tag + "probe", "Al")
        gvxr.setDensity(tag + "probe", 2.7, "g/cm3")
        gvxr.addPolygonMeshAsOuterSurface(tag + "probe")
        empty = np.asarray(gvxr.computeXRayImage(False), np.float64)
        flat = float(np.median(empty))
        assert np.ptp(empty) <= 1e-6 * flat and flat > 0, (empty.min(), empty.max())
        gvxr.removePolygonMeshesFromXRayRenderer()
        gvxr.removePolygonMeshesFromSceneGraph()
        # Matrix cylinder (tall, so the band never sees its ends) and inclusions.
        parts = [(tag + "matrix", "cyl", (cx, cy, 0), R, 60 * pitch, GV_MATERIALS[int(rng.integers(3, 5))])]
        for i in range(int(np.clip((s["radius_px"] / 15) ** 2 * 0.5, 6, 160))):
            r = rng.uniform(0.04, 0.16) * R
            p = rng.uniform(-1, 1, 2) * 0.8 * R
            if np.hypot(*p) > 0.85 * R - r:
                continue
            kind = str(rng.choice(["sphere", "cube", "cylz"]))
            parts.append((f"{tag}inc{i}", kind, (cx + p[0], cy + p[1], rng.uniform(-6, 6) * pitch), r, r, GV_MATERIALS[int(rng.integers(0, 3))]))
        for label, kind, centre, r, extra, (compound, density) in parts:
            if kind == "cyl":
                gvxr.makeCylinder(label, 180, extra * 2, r, "mm")
            elif kind == "cylz":
                gvxr.makeCylinder(label, 48, 4 * r, r, "mm")
            elif kind == "sphere":
                gvxr.makeSphere(label, 24, 24, r, "mm")
            else:
                gvxr.makeCube(label, 1.6 * r, "mm")
                gvxr.rotateNode(label, float(rng.uniform(0, 90)), 0, 0, 1)
            if kind in ("cyl", "cylz"):
                gvxr.rotateNode(label, 90, 1, 0, 0)  # gVXR cylinders lie along y; stand them along z
            gvxr.translateNode(label, centre[0], centre[1], centre[2], "mm")
            gvxr.setCompound(label, compound)
            gvxr.setDensity(label, density, "g/cm3")
            if label == tag + "matrix":
                gvxr.addPolygonMeshAsOuterSurface(label)
            else:
                gvxr.addPolygonMeshAsInnerSurface(label)
        th = np.deg2rad(angles_of(s))
        out = np.empty((len(th), ROWS, n), np.float32)
        for k, t in enumerate(th):
            uhat = np.array([np.cos(t), -np.sin(t), 0.0])
            ray = np.array([np.sin(t), np.cos(t), 0.0])
            centre = s["center_px"] * pitch * uhat
            gvxr.setSourcePosition(*(centre - 100 * ray), "mm")
            gvxr.setDetectorPosition(*(centre + 100 * ray), "mm")
            gvxr.setDetectorUpVector(0, 0, 1)
            img = np.asarray(gvxr.computeXRayImage(False), np.float64)
            if k == 0:
                right = np.asarray(gvxr.getDetectorRightVector())
                assert np.allclose(right, uhat, atol=1e-5), (right, uhat)
            img = img.reshape(ROWS, sub, n, sub).mean(axis=(1, 3))
            out[k] = (-np.log(np.maximum(img, 1e-12) / flat)).astype(np.float32)
        gvxr.removePolygonMeshesFromXRayRenderer()
        gvxr.removePolygonMeshesFromSceneGraph()
        return out


RENDER = {"analytic": render_analytic, "astra": render_astra, "tigre": render_tigre,
          "tomojax": render_tomojax, "gvxr": render_gvxr}


# --------------------------------------------------------------------------- defects and correction
def real_detector(s, rng):
    """Flat frames (pre, post), dark frames and stripe pattern for an n-column window, in counts."""
    n = s["n"]
    if s["flats"] == "aps":
        z = np.load(SRC / "aps.npz")
        r0 = int(rng.integers(0, z["flat"].shape[1] - ROWS + 1))
        c0 = int(rng.integers(0, z["flat"].shape[2] - n + 1))
        win = (slice(None), slice(r0, r0 + ROWS), slice(c0, c0 + n))
        pre = post = z["flat"][win]
        dark = z["dark"][win]
        stripe = z["stripe"][r0:r0 + ROWS, c0:c0 + n]
        src = {"flats": "aps", "rows": [r0, r0 + ROWS], "cols": [c0, c0 + n], "stripes": "aps"}
    else:
        z = np.load(SRC / f"{s['flats']}.npz")
        b = s["band"]
        c0 = int(rng.integers(0, z[f"pre_flat_{b}"].shape[2] - n + 1))
        win = (slice(None), slice(None), slice(c0, c0 + n))
        pre, post, dark = z[f"pre_flat_{b}"][win], z[f"post_flat_{b}"][win], z[f"dark_{b}"][win]
        st = np.load(SRC / "stripes-diad.npz")
        name = str(rng.choice(sorted(st.files)))
        r0 = int(rng.integers(0, 32 - ROWS + 1))
        sc0 = int(rng.integers(0, st[name].shape[1] - n + 1))
        stripe = st[name][r0:r0 + ROWS, sc0:sc0 + n]
        src = {"flats": s["flats"], "rows": list(DIAD_BANDS[b]), "cols": [c0, c0 + n],
               "stripes": f"{name} rows {1064 + r0}:{1064 + r0 + ROWS} cols {sc0}:{sc0 + n}"}
    return pre, post, dark, stripe, src


def corrupt(s, p, rng):
    pre, post, dark, stripe, src = real_detector(s, rng)
    dmean = dark.mean(0)
    pre_d, post_d = pre - dmean, post - dmean
    scale = s["photons"] / float(np.mean(np.concatenate([pre_d, post_d])))
    views = p.shape[0]
    t = np.linspace(0, 1, views)
    i_pre = rng.integers(0, len(pre), views)
    i_post = rng.integers(0, len(post), views)
    i_dark = rng.integers(0, len(dark), views)
    if s["stripes"]:
        p = p + stripe[None]
    counts = np.empty_like(p)
    for k in range(views):
        lit = scale * ((1 - t[k]) * pre_d[i_pre[k]] + t[k] * post_d[i_post[k]])
        counts[k] = rng.poisson(np.maximum(lit, 0) * np.exp(-p[k])) + dark[i_dark[k]]
    flat_mean = scale * np.concatenate([pre_d, post_d]).mean(0)
    corrected = -np.log(np.maximum(counts - dmean, 0.5) / np.maximum(flat_mean, 1.0))
    return corrected.astype(np.float32), src


def com_axis(clean, angles_deg) -> float:
    """Axis from the projected centre of mass: fit a + b cos t + c sin t; return a as a centre."""
    n = clean.shape[2]
    mass = clean.sum(axis=(1, 2))
    col = (clean.sum(axis=1) * np.arange(n)).sum(axis=1) / mass
    t = np.deg2rad(angles_deg)
    A = np.column_stack([np.ones_like(t), np.cos(t), np.sin(t)])
    a = np.linalg.lstsq(A, col, rcond=None)[0][0]
    return float((n - 1) / 2 - a)


def make(ids) -> None:
    scans = json.loads((H / "plan.json").read_text())
    (H / "scans").mkdir(parents=True, exist_ok=True)
    for s in scans:
        if ids and s["id"] not in ids and s["model"] not in ids:
            continue
        target = H / "scans" / f"{s['id']}.npz"
        if target.exists():
            continue
        rng = np.random.default_rng(s["seed"])
        import time

        t0 = time.perf_counter()
        clean = RENDER[s["model"]](s, rng)
        clean = clean * (s["peak"] / float(np.percentile(clean, 99.9)))
        check = None if s["truncated"] else com_axis(clean, angles_of(s))
        proj, src = corrupt(s, clean, rng)
        np.savez(target, projections=proj, angles_deg=angles_of(s))
        meta = {"id": s["id"], "com_center_px": check, "sources": src, "seconds": time.perf_counter() - t0,
                "clean_max": float(clean.max()), "corrected_rms_defect": float(np.sqrt(np.mean((proj - clean) ** 2)))}
        (H / "scans" / f"{s['id']}.json").write_text(json.dumps(meta))
        err = None if check is None else check - s["center_px"]
        print(s["id"], s["family"], s["n"], s["views"], f"c={s['center_px']:.2f}", f"com err={err}", f"{meta['seconds']:.1f} s", flush=True)


def manifest() -> None:
    scans = json.loads((H / "plan.json").read_text())
    rows = []
    for s in scans:
        f = H / "scans" / f"{s['id']}.npz"
        meta = json.loads((H / "scans" / f"{s['id']}.json").read_text())
        rows.append({**s, **{k: meta[k] for k in ("com_center_px", "sources", "corrected_rms_defect")},
                     "file": f"scans/{f.name}", "sha256": hashlib.sha256(f.read_bytes()).hexdigest()})
    versions = {}
    for mod in ("tomojax", "astra", "tigre", "numpy", "cupy"):
        try:
            versions[mod] = __import__(mod).__version__
        except Exception as e:  # recorded, not fatal
            versions[mod] = repr(e)
    versions["gvxr"] = "2.0.10"
    real_rows = []
    if (H / "real.json").exists():
        for e in json.loads((H / "real.json").read_text()):
            real_rows.append({**e, "sha256": hashlib.sha256((H / e["file"]).read_bytes()).hexdigest()})
    out = {"name": "centre-heldout-v1", "seed": SEED, "convention": "axis at column (n-1)/2 - center_px",
           "generator": "heldout.py", "generator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
           "versions": versions, "scans": rows, "real": real_rows}
    (H / "manifest.json").write_text(json.dumps(out, indent=1))
    print(len(rows), "scans in manifest", flush=True)


# --------------------------------------------------------------------------- real scans, known crop shifts
DIAD_NAMES = ["k11-52544", "k11-52548", "k11-52549", "k11-52551", "k11-52553", "k11-52555", "k11-52557",
              "k11-52559", "k11-52561", "k11-52563", "k11-52567", "k11-52595", "k11-52605", "k11-52607",
              "k11-52609", "k11-52611", "k11-52613", "k11-52615", "k11-52617", "k11-52619", "k11-52621",
              "k11-52625"]
CROPS_PER_SCAN = 4


def real() -> None:
    """8-row bands of real scans and, per scan, four crops with seeded widths.

    Cropping k_l columns on the left and k_r on the right moves the axis by exactly (k_l - k_r) / 2
    px in this convention, whatever the true centre is; that shift is the truth.
    """
    import h5py

    out = H / "real"
    out.mkdir(parents=True, exist_ok=True)
    entries = []
    for name in DIAD_NAMES:
        target = out / f"{name}.npz"
        if not target.exists():
            z = np.load(C / "data/diad" / f"{name}.npz")
            np.savez(target, projections=np.ascontiguousarray(z["proj"][:, 12:20]), angles_deg=z["angles"])
        entries.append({"id": name, "source": "DIAD k11 (corrected by TomoJAX, rows 1076:1084)", "reference_px": None})
    i13 = out / "i13-159815.npz"
    if not i13.exists():
        z = np.load(SRC / "i13-159815.npz")
        np.savez(i13, projections=z["proj"], angles_deg=z["angles"])
    entries.append({"id": "i13-159815", "source": "Diamond I13 159815 raw TIFFs, rows 1076:1084, mean flats/darks",
                    "reference_px": 120.0, "reference_note": "Savu record: centre_of_rotation 718.5 in columns 441:-688"})
    aps = out / "aps-2bm.npz"
    if not aps.exists():
        with h5py.File(SRC / "aps-test_data.h5") as h:
            data = h["exchange/data"][:, 7:15].astype(np.float32)
            white = h["exchange/data_white"][:, 7:15].astype(np.float32)
            dark = h["exchange/data_dark"][:, 7:15].astype(np.float32)
            theta = h["exchange/theta"][()]
        corr = -np.log(np.maximum(data - dark.mean(0), 0.5) / np.maximum(white.mean(0) - dark.mean(0), 1.0))
        np.savez(aps, projections=corr.astype(np.float32), angles_deg=np.asarray(theta, np.float64))
    entries.append({"id": "aps-2bm", "source": "APS 2-BM tomocupy test data, rows 7:15, mean flats/darks", "reference_px": None})
    rng = np.random.default_rng(SEED + 1)
    for e in entries:
        z = np.load(out / f"{e['id']}.npz")
        n = z["projections"].shape[2]
        crops = [[0, 0]]
        for _ in range(CROPS_PER_SCAN):
            side = rng.choice(["left", "right", "both"])
            kl = int(rng.uniform(0.04, 0.3) * n) if side in ("left", "both") else 0
            kr = int(rng.uniform(0.04, 0.3) * n) if side in ("right", "both") else 0
            crops.append([kl, kr])
        e.update(file=f"real/{e['id']}.npz", n=n, views=int(z["projections"].shape[0]),
                 crops=crops, shifts_px=[(kl - kr) / 2 for kl, kr in crops])
    (H / "real.json").write_text(json.dumps(entries, indent=1))
    print(len(entries), "real scans", flush=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).parent))
    cmd = sys.argv[1]
    {"sources": sources, "plan": plan, "make": lambda: make(sys.argv[2:]), "real": real, "manifest": manifest}[cmd]()
