"""Run every centre finder on the frozen held-out set (heldout/manifest.json).

    heldout_run.py tomojax      # tj.align(fit="center"): direct default, and method="joint" (tj env, GPU)
    heldout_run.py algotom      # find_center_vo: defaults, and a search over +-0.46 n (tj env)
    heldout_run.py tomopy       # find_center_vo: defaults, and smin/smax +-0.46 n (tomography module)

The default and wide settings were frozen before the original comparison. The moderate window was chosen afterwards. Each file's sha256 is checked against the
manifest before use. Vo receives the central row's sinogram over the first 180 degrees.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

C = Path(os.environ["C"])
H = Path(os.environ.get("HELDOUT", C / "heldout"))
OUT = Path(os.environ.get("HELDOUT_RESULTS", C / "results" / H.name))
OUT.mkdir(parents=True, exist_ok=True)
WIDE = 0.46
MODERATE = 0.30  # The narrower search reported after the original frozen comparison.


SHARD = sys.argv[2] if len(sys.argv) > 2 else None  # "k/K": this job takes items k, k+K, ...; settings unchanged


def done_ids(lib):
    """Ids already scored by any earlier run or shard of this library (resume)."""
    ids = set()
    for f in OUT.glob(f"{lib}*.json"):
        ids |= {r["id"] for r in json.loads(f.read_text())}
    return ids


def items(skip=frozenset(), lib=None):
    """Synthetic scans (truth known), then every crop of every real scan (shift known).

    SHARD "k/K" takes items k, k+K, ... in manifest order. SHARD "rk/K" takes the items not yet
    scored, from the end backwards, and skips any another shard has scored since (needs ``lib``).
    """
    manifest = json.loads((H / "manifest.json").read_text())
    reverse = bool(SHARD) and SHARD.startswith("r")
    k, K = map(int, SHARD.lstrip("r").split("/")) if SHARD else (0, 1)
    work = [("synthetic", s, None) for s in manifest["scans"]]
    for e in manifest.get("real", []):
        work += [("real", e, ((kl, kr), shift)) for (kl, kr), shift in zip(e["crops"], e["shifts_px"], strict=True)]

    def ident(kind, entry, crop):
        return entry["id"] if kind == "synthetic" else f"{entry['id']}:{crop[0][0]}:{crop[0][1]}"

    if reverse:
        work = [w for w in work if ident(*w) not in skip][::-1][k::K]
    else:
        work = [w for n, w in enumerate(work) if n % K == k and ident(*w) not in skip]
    for kind, entry, crop in work:
        if reverse and ident(kind, entry, crop) in done_ids(lib):
            continue
        f = H / entry["file"]
        if hashlib.sha256(f.read_bytes()).hexdigest() != entry["sha256"]:
            raise RuntimeError(f"{f} does not match the manifest")
        z = np.load(f)
        if kind == "synthetic":
            yield ({"id": entry["id"], "set": "synthetic", "truth": entry["center_px"], "rows": entry["rows"]},
                   z["projections"], z["angles_deg"])
            continue
        proj = z["projections"]
        (kl, kr), shift = crop
        sub = np.ascontiguousarray(proj[:, :, kl : proj.shape[2] - kr])
        yield ({"id": ident(kind, entry, crop), "set": "real", "scan": entry["id"], "shift": shift, "truth": None,
                "rows": proj.shape[1]}, sub, z["angles_deg"])


def half_turn_sinogram(proj, angles):
    keep = np.abs(angles - angles[0]) <= 180.0 + 1e-6
    return np.ascontiguousarray(proj[keep][:, proj.shape[1] // 2, :]), keep


def px(col, n):
    return (n - 1) / 2 - float(col)


def save(name, rows):
    if SHARD:
        name = f"{name}-s{SHARD.split('/')[0]}"  # "r0/6" writes -sr0
    path = OUT / f"{name}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=1, allow_nan=False))
    tmp.replace(path)


def previous_rows(lib):
    suffix = f"-s{SHARD.split('/')[0]}" if SHARD else ""
    path = OUT / f"{lib}{suffix}.json"
    return json.loads(path.read_text()) if path.exists() else []


def measure(row, mode, truth, fit):
    start = time.perf_counter()
    try:
        estimate = float(fit())
        if not np.isfinite(estimate):
            raise ValueError(f"nonfinite estimate: {estimate}")
    except Exception as exc:
        estimate = None
        row[f"{mode}_failure"] = repr(exc)[:300]
    row[mode] = {"estimate": estimate, "error": estimate - truth if estimate is not None and truth is not None else None,
                 "seconds": time.perf_counter() - start}


def run_tomojax():
    import tomojax as tj

    rows = previous_rows("tomojax")
    for s, proj, angles in items(done_ids("tomojax"), "tomojax"):
        n, r = proj.shape[2], s["rows"]
        geo = tj.ParallelGeometry(tj.Grid(n, n, r, 1.0, 1.0, 1.0), tj.Detector(n, r, 1.0, 1.0), angles)
        scan = tj.Scan(proj, geo)
        row = dict(s, job=os.environ.get("SLURM_JOB_ID"), node=os.uname().nodename)
        for mode, kw in (("default", {}), ("joint", {"method": "joint"})):
            measure(row, mode, s["truth"], lambda: tj.align(scan, fit="center", **kw).info["calibration"]["center"]["change"])
        rows.append(row)
        print(row, flush=True)
        save("tomojax", rows)


def run_algotom():
    from algotom.prep.calculation import find_center_vo

    rows = previous_rows("algotom")
    for s, proj, angles in items(done_ids("algotom"), "algotom"):
        sino, _ = half_turn_sinogram(proj, angles)
        n = sino.shape[1]
        row = dict(s, job=os.environ.get("SLURM_JOB_ID"), node=os.uname().nodename)
        for mode, kw in ((name, {} if width is None else {"start": (n - 1) / 2 - width * n, "stop": (n - 1) / 2 + width * n})
                         for name, width in (("default", None), ("wide", WIDE), ("moderate", MODERATE))):
            for count, suffix in ((4, ""), (int(os.environ["SLURM_CPUS_PER_TASK"]), "_all_cpus")):
                measure(row, mode + suffix, s["truth"], lambda: px(find_center_vo(sino, ncore=count, **kw), n))
        rows.append(row)
        print(row, flush=True)
        save("algotom", rows)


def run_tomopy():
    import tomopy

    rows = previous_rows("tomopy")
    for s, proj, angles in items(done_ids("tomopy"), "tomopy"):
        _, keep = half_turn_sinogram(proj, angles)
        tomo = np.ascontiguousarray(proj[keep])
        n = tomo.shape[2]
        row = dict(s, job=os.environ.get("SLURM_JOB_ID"), node=os.uname().nodename, tomopy=tomopy.__version__)
        for mode, kw in ((name, {} if width is None else {"smin": -width * n, "smax": width * n})
                         for name, width in (("default", None), ("wide", WIDE), ("moderate", MODERATE))):
            for count, suffix in ((2, ""), (int(os.environ["SLURM_CPUS_PER_TASK"]), "_all_cpus")):
                measure(row, mode + suffix, s["truth"], lambda: px(tomopy.find_center_vo(tomo, ind=tomo.shape[1] // 2, ncore=count, **kw), n))
        rows.append(row)
        print(row, flush=True)
        save("tomopy", rows)


if __name__ == "__main__":
    {"tomojax": run_tomojax, "algotom": run_algotom, "tomopy": run_tomopy}[sys.argv[1]]()
