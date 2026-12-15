"""Check the centre finders' setup on clean renders of the held-out scans (a diagnostic, not the set).

    vo_check.py tomojax           # tj.align(fit="center"), default
    vo_check.py algotom           # find_center_vo, default and +-0.46 n, as in heldout_run.py
    vo_check.py tomopy            # find_center_vo, default and smin/smax +-0.46 n (tomography module)

Same objects, axes and seeds as the frozen set (heldout.py RENDER with each scan's seed), but no
noise, flats, darks or rings. Settings and the offset convention are those of heldout_run.py.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

C = Path(os.environ["C"])
H, CK = C / "heldout", C / "heldout-clean"
OUT = C / "results" / "heldout-clean"
WIDE = 0.46


def scans():
    plan = {s["id"]: s for s in json.loads((H / "plan.json").read_text())}
    files = sorted((CK / "scans").glob("*.npz"))
    shard = int(os.environ["SLURM_ARRAY_TASK_ID"])
    for f in files[shard::8]:
        z = np.load(f)
        yield plan[f.stem], z["projections"], z["angles_deg"]


def half_turn(proj, angles):
    keep = np.abs(angles - angles[0]) <= 180.0 + 1e-6
    return np.ascontiguousarray(proj[keep]), keep


def px(col, n):
    return (n - 1) / 2 - float(col)


def record(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}-s{os.environ['SLURM_ARRAY_TASK_ID']}.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=1, allow_nan=False))
    tmp.replace(path)


def main():
    cmd = sys.argv[1]
    rows = []
    for s, proj, angles in scans():
        n = proj.shape[2]
        row = {"id": s["id"], "truth": s["center_px"], "n": n, "truncated": s["truncated"], "node": os.uname().nodename, "job": os.environ["SLURM_JOB_ID"]}
        if cmd == "tomojax":
            import tomojax as tj

            geo = tj.ParallelGeometry(tj.Grid(n, n, proj.shape[1], 1.0, 1.0, 1.0), tj.Detector(n, proj.shape[1], 1.0, 1.0), angles)
            t = time.perf_counter()
            est = float(tj.align(tj.Scan(proj, geo), fit="center").info["calibration"]["center"]["change"])
            row["default"] = {"estimate": est, "seconds": time.perf_counter() - t}
        elif cmd == "algotom":
            from algotom.prep.calculation import find_center_vo

            sino = half_turn(proj, angles)[0][:, proj.shape[1] // 2, :]
            for mode, kw in (("default", {}), ("wide", {"start": (n - 1) / 2 - WIDE * n, "stop": (n - 1) / 2 + WIDE * n})):
                t = time.perf_counter()
                row[mode] = {"estimate": px(find_center_vo(sino, ncore=4, **kw), n), "seconds": time.perf_counter() - t}
        elif cmd == "tomopy":
            import tomopy

            tomo = half_turn(proj, angles)[0]
            for mode, kw in (("default", {}), ("wide", {"smin": -WIDE * n, "smax": WIDE * n})):
                t = time.perf_counter()
                row[mode] = {"estimate": px(tomopy.find_center_vo(tomo, ind=tomo.shape[1] // 2, ncore=2, **kw), n),
                             "seconds": time.perf_counter() - t}
        rows.append(row)
        print(row, flush=True)
        record(cmd, rows)


if __name__ == "__main__":
    main()
