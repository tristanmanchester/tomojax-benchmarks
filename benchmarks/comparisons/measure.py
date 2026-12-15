"""Measure a full native acquisition. JSONL contains progress clocks and solver storage records."""

import argparse
import cProfile
from dataclasses import replace
import logging
import json
import os
from pathlib import Path
import resource
import time

import jax
import numpy as np
import tomojax as tj
from tomojax import progress
from tomojax.errors import Canceled


def source(args):
    if args.case == "walnut":
        from walnut import load_orbits
        from walnut_alignment import _scan

        path = Path(os.environ["W"]) / "data/walnut/Walnut1"
        data, _ = load_orbits(path, [1, 2, 3], 1)
        return _scan(path, data, "scan_geom_original.geom", 1, 1)
    path = Path(args.case)
    if path.name == "k11-54013.nxs":
        import h5py

        with h5py.File(path) as h:
            sample = h["entry/instrument/EtherCAT/image_key"][()] == 0
            angles = h["entry/imaging_sum/smaract_zrot"][()][sample]
        geometry = tj.LaminographyGeometry(
            tj.Grid(704, 704, 234, 6.48, 6.48, 6.48),
            tj.Detector(640, 540, 2.16, 2.16),
            angles,
            tilt=-30.9,
        )
        return tj.load_frames(path, geometry=geometry).corrected()
    return tj.load_frames(path).corrected()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("output", type=Path)
    parser.add_argument("--dims", nargs=3, type=int, default=(3001, 2160, 2560))
    parser.add_argument("--fit", nargs="+", default=["translations"])
    parser.add_argument("--resolution", type=int)
    parser.add_argument("--split", choices=["full", "even", "odd", "train"], default="full")
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    logging.getLogger("tifffile").setLevel(logging.ERROR)
    start = time.monotonic()
    with (out / "events.jsonl").open("a", buffering=1) as log:

        def record(**fields):
            print(
                json.dumps(
                    dict(
                        seconds=time.monotonic() - start,
                        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                        **fields,
                    ),
                    default=str,
                ),
                file=log,
            )

        record(
            pid=os.getpid(),
            job=os.environ.get("SLURM_JOB_ID"),
            node=os.uname().nodename,
            devices=list(map(str, jax.devices())),
            source=tj.__file__,
        )
        truth = None
        if args.case.startswith("twin-"):
            from twin import make

            scan, truth = make(args.case.removeprefix("twin-"), tuple(args.dims))
        else:
            scan = source(args)
        full = scan
        if args.split != "full":
            if scan.view_positions is None:
                full = replace(scan, view_positions=np.arange(len(scan.angles), dtype=float))
            index = np.arange(len(scan.angles))
            take = index % 6 != 5 if args.split == "train" else index % 2 == (args.split == "odd")
            if args.split == "train":
                scan = full.selected(take)
            else:
                from tomojax._scan.model import selected_scan

                first = int(args.split == "odd")
                scan = selected_scan(full, index[take], full.projections[first::2])
        record(shape=scan.projections.shape)
        timed_step = None
        level = 0

        def event(e):
            nonlocal level, timed_step
            if os.environ.get("TRACE_STEP"):
                import cupy

                if isinstance(e, progress.Started):
                    level += e.name == "level"
                    if level == 2 and e.label == "Gauss-Newton step 2":
                        cupy.cuda.runtime.profilerStart()
                        timed_step = e.task
                if isinstance(e, progress.Finished) and e.task == timed_step:
                    cupy.cuda.runtime.profilerStop()
                    if os.environ.get("TRACE_ONLY"):
                        record(capture_finished=True, event=progress.to_json(e))
                        raise SystemExit(0)

            if isinstance(
                e, (progress.Started, progress.Finished, progress.Advanced, progress.Paused)
            ):
                record(event=progress.to_json(e))

        profile = cProfile.Profile()
        begin = time.monotonic()
        try:
            with profile, progress.watch(event):
                result = tj.align(
                    scan,
                    fit=tuple(args.fit),
                    resolution=args.resolution,
                    checkpoint=out / "checkpoint",
                )
                jax.block_until_ready(result.image)
        finally:
            profile.dump_stats(str(out / "fit.pstats"))
        elapsed = time.monotonic() - begin
        image = None if result.image is None else np.asarray(result.image)
        if image is not None:
            np.save(out / "image.npy", image)
        if result.poses is not None:
            np.save(out / "poses.npy", result.poses)
        summary = dict(
            case=args.case,
            shape=scan.projections.shape,
            fit=args.fit,
            wall_s=elapsed,
            info=result.info,
            memory=jax.devices()[0].memory_stats(),
        )
        if truth is not None:
            from twin import metrics

            summary["accuracy"] = metrics(result, truth)
        if args.split != "full":
            from verify_real import validation

            summary["validation"] = validation(full, scan, result, take, out)
        (out / "fit.json").write_text(json.dumps(summary, default=str))
        record(done=True, wall_s=elapsed)


if __name__ == "__main__":
    try:
        main()
    except Canceled:
        raise SystemExit(130)
