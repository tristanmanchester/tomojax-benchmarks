"""Translation alignment on a known-pose parallel twin: TomoJAX tj.align against TomoPy.

    align_compare.py make VIEWS ROWS COLS     # translation-only twin -> $C/runs (tj env, GPU)
    align_compare.py tomojax VIEWS ROWS COLS  # tj.align(fit="translations"), three repeats
    align_compare.py tomopy VIEWS ROWS COLS   # align_joint and align_seq (tomography module env)
    align_compare.py score VIEWS ROWS COLS    # landmark RMS of every result (tj env)

The twin is the alignment study's Gaussian-mixture specimen (bench/fit_alignment.py
phantom) with analytic ray integrals, drift, a slip and 0.45 px jitter on both detector
axes, ring offsets and 20,000-count noise, but no rotation jitter: TomoPy's methods fit
image translations only. Scores are the alignment study's landmark RMS in detector pixels
after one rigid gauge (scripts/astra-alignment/twin.py).
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

C = Path(os.environ["C"])
W = Path(os.environ["W"])
BLOCK = int(sys.argv[5]) if len(sys.argv) > 5 else None
OUT = C / "results" / (f"align-r{BLOCK}" if BLOCK else "align")
OUT.mkdir(parents=True, exist_ok=True)


def setup():
    os.environ["A"] = str(C)  # twin cache in $C/runs
    (C / "runs").mkdir(exist_ok=True)
    import twin

    def trajectory(kind, dims):
        import tomojax as tj
        from fit_alignment import scan_rays

        views, rows, cols = dims
        nominal = twin.geometry(kind, rows, cols, views)
        at = np.linspace(0, 1, views)
        rng = np.random.default_rng(3789)
        poses = np.zeros((views, 6))
        poses[:, 3] = (3 * np.sin(4 * np.pi * at) + 2 * (at > 0.44) + rng.normal(0, 0.45, views)) * 48 / cols
        poses[:, 4] = (4 * np.cos(2 * np.pi * at) - 1.2 * (at > 0.74) + rng.normal(0, 0.45, views)) * 48 / cols
        poses -= poses.mean(axis=0)
        dummy = np.broadcast_to(np.float32(0), dims)
        return nominal, scan_rays(tj.Scan(dummy, nominal).with_poses(poses))

    def phantom():
        # bench/fit_alignment.phantom() now returns Primitives; twin.make wants quadratic forms.
        from fit_alignment import phantom as primitives

        g = primitives()
        inv = [np.linalg.inv(a) for a in g.axes]
        return list(g.center), [i.T @ i for i in inv], list(g.density)

    twin.trajectory = trajectory
    twin.phantom = phantom
    return twin


def dims_of(argv):
    return tuple(int(v) for v in argv[:3])


def main():
    cmd, dims = sys.argv[1], dims_of(sys.argv[2:5])
    tag = "-".join(map(str, dims))
    if cmd == "make":
        twin = setup()
        scan, _ = twin.make("parallel", dims)
        np.save(C / "runs" / f"angles-{tag}.npy", np.asarray(scan.angles))
        print(scan.projections.shape)
    elif cmd == "tomojax":
        twin = setup()
        import tomojax as tj

        scan, truth = twin.make("parallel", dims)
        scan = replace(scan, projections=np.asarray(scan.projections))
        rows = []
        for rep in range(2 if BLOCK else 4):
            t = time.perf_counter()
            result = tj.align(scan, fit="translations")
            dt = time.perf_counter() - t
            acc = twin.metrics(result, truth)
            rows.append({"block": BLOCK, "job": os.environ.get("SLURM_JOB_ID"), "rep": rep, "cold": rep == 0, "seconds": dt, **acc})
            np.save(OUT / f"tomojax-poses-{tag}.npy", np.asarray(result.poses))
            print(rows[-1], flush=True)
        (OUT / f"tomojax-{tag}.json").write_text(json.dumps(rows, indent=1, default=float))
    elif cmd == "tomopy":
        import tomopy

        data = np.load(C / "runs" / f"twin-parallel-{dims[0]}-{dims[1]}-{dims[2]}.npy")
        ang = np.deg2rad(np.load(C / "runs" / f"angles-{tag}.npy"))
        runs = {
            "joint-default": ("align_joint", {}),
            "joint-demo": ("align_joint", {"iters": 100, "upsample_factor": 100, "rin": 0.8, "rout": 0.95}),
            "seq-default": ("align_seq", {}),
        }
        rows = []
        for name, (fn, kw) in runs.items():
            if BLOCK and name == "joint-demo" and BLOCK != 1:
                continue
            for rep in range(1 if BLOCK else 3 if name != "joint-demo" else 1):
                t = time.perf_counter()
                _, sx, sy, conv = getattr(tomopy, fn)(data.copy(), ang, debug=False, **kw)
                dt = time.perf_counter() - t
                np.save(OUT / f"tomopy-{name}-{tag}.npy", np.stack([sx, sy]))
                rows.append({"block": BLOCK, "job": os.environ.get("SLURM_JOB_ID"), "run": name, "rep": rep, "seconds": dt, "tomopy": tomopy.__version__,
                             "ncore": os.environ.get("SLURM_CPUS_PER_TASK"), "settings": kw})
                print(rows[-1], flush=True)
                (OUT / f"tomopy-{tag}.json").write_text(json.dumps(rows, indent=1))
    elif cmd == "score":
        twin = setup()
        import tomojax as tj
        from fit_alignment import scan_rays, score

        scan, truth = twin.make("parallel", dims)
        pitch = scan.detector.du
        res = {"declared": score(scan_rays(scan), truth)[:2]}
        for name in ("joint-default", "joint-demo", "seq-default"):
            f = OUT / f"tomopy-{name}-{tag}.npy"
            if not f.exists():
                continue
            sx, sy = np.load(f)  # TomoPy: sx is the row shift, sy the column shift
            for sign in (1, -1):
                poses = np.zeros((len(sx), 6))
                poses[:, 3] = sign * sy * pitch
                poses[:, 4] = sign * sx * pitch
                res[f"{name}{'' if sign > 0 else '-flipped'}"] = score(scan_rays(scan.with_poses(poses)), truth)[:2]
        print(json.dumps(res, default=float, indent=1))
        (OUT / f"score-{tag}.json").write_text(json.dumps(res, default=float, indent=1))


if __name__ == "__main__":
    main()
