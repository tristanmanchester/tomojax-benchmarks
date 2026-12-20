"""Reconstruct one real scan per process using the pinned TomoJAX checkout.

JSON includes the cold file-to-host-volume time (including JAX startup, excluding
imports and serialization), reconstruction settings and output grid.
"""

import os
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time

import h5py
import jax
import numpy as np
import tomojax as tj
from tomojax.corrections import Rings

DATA = Path(os.environ["DATA"])
SCRATCH = Path(os.environ["OUTPUT"])
RESULT = SCRATCH
CHECKOUT = Path(tj.__file__).resolve().parents[2]
I13 = DATA / "i13/159815.nxs"


def parallel(case, stride, rings, align):
    if case == "i13":
        # Savu's measured axis and column crop. Use one native row for the
        # few-view study so the TV penalty has no unmeasured axial neighbours.
        frames = tj.load_frames(
            I13, detector=tj.Detector(2560, 2160, 1, 1, center=(120, 0))
        )
        frames = frames.cropped(slice(1080, 1081), slice(441, 1872))
    else:
        path = DATA / "i12/full_rows1048-1111.nxs"
        frames = tj.load_frames(path).cropped(slice(1, 4), slice(None))
    # Fit correction statistics only on acquired views at each sampling rate.
    scan = frames.selected(slice(None, None, stride)).corrected().held()
    if case == "i12" or align:
        scan = tj.align(scan, fit="center").scan
    if rings:
        scan = scan.corrected(Rings())
    grid = tj.Grid(
        scan.detector.nu,
        scan.detector.nu,
        scan.detector.nv,
        1,
        1,
        1,
        vol_center=scan.grid.vol_center,
    )
    return scan, grid


def walnut(stride, calibrated, size):
    # The upstream importer applies CWI FleX-ray portrait readout and reverse view order.
    sys.path.insert(0, str(CHECKOUT / "examples"))
    from _walnut import COLUMNS, ROWS, VIEWS, load_orbit

    directory = DATA / "walnuts/Walnut1"
    projections, vectors = load_orbit(directory, 2, stride)
    if calibrated:
        path = directory / "Projections/tubeV2/scan_geom_corrected.geom"
        vectors = np.loadtxt(path)[:VIEWS:stride]
    box = {f"WindowMin{k}": -25.05 for k in "XYZ"} | {
        f"WindowMax{k}": 25.05 for k in "XYZ"
    }
    scan = tj.Scan.from_astra(
        projections,
        {
            "type": "cone_vec",
            "DetectorRowCount": ROWS,
            "DetectorColCount": COLUMNS,
            "Vectors": vectors,
        },
        {
            "GridColCount": size,
            "GridRowCount": size,
            "GridSliceCount": size,
            "option": box,
        },
    )
    scan = scan.binned(2 if size == 251 else 1)
    return scan, scan.grid


def lamino(case, sign, stride, align):
    tem = case == "tem"
    path = DATA / "k11" / ("k11-67208_binned.nxs" if tem else "k11-54013.nxs")
    angle_name = "smaract_zrot_value_set" if tem else "smaract_zrot"
    with h5py.File(path) as f:
        sample = np.asarray(f["entry/instrument/EtherCAT/image_key"]) == 0
        angles = np.asarray(f["entry/imaging_sum/" + angle_name], dtype=float)[sample]
    pitch = 2.16  # 4 x 0.54 um native pixels
    grid = tj.Grid(384, 384, 161, 4.32, 4.32, 4.32)
    geometry = tj.LaminographyGeometry(
        grid,
        tj.Detector(640, 540, pitch, pitch),
        angles,
        tilt=sign * (35 if tem else 35.2),
    )
    frames = tj.load_frames(path, geometry=geometry).selected(slice(None, None, stride))
    scan = frames.corrected().held()
    if align:
        scan = tj.align(scan).scan
    return scan, grid


def run(args):
    start = time.perf_counter()
    if args.case in ("i13", "i12"):
        scan, grid = parallel(args.case, args.stride, not args.plain, args.align)
    elif args.case == "walnut":
        scan, grid = walnut(args.stride, args.calibrated, args.size)
    else:
        scan, grid = lamino(args.case, args.sign, args.stride, args.align)
    if args.plane == "xy":
        grid = tj.Grid(640, 640, 1, 2.16, 2.16, 2.16, vol_center=[0, 0, args.height])
    elif args.plane == "xz":
        grid = tj.Grid(640, 1, 321, 2.16, 2.16, 2.16, vol_center=[0, -60, 0])
    options = {}
    if args.iterations is not None:
        options["iterations"] = args.iterations
    if args.filter:
        options["filter"] = args.filter
    loaded = time.perf_counter()
    recon = tj.reconstruct(scan, args.method, grid=grid, **options)
    vol = np.asarray(recon.volume, dtype=np.float32)
    seconds = time.perf_counter() - start
    if not np.isfinite(vol).all() or vol.min() == vol.max():
        raise ValueError("Invalid volume")
    jax_devices = jax.devices()
    key = f"{args.case}-{args.method}-v{args.stride}"
    if args.case in ("tem", "ruby"):
        key += f"-s{args.sign}"
    if args.calibrated:
        key += "-calibrated"
    if args.size != 251:
        key += f"-n{args.size}"
    if args.plain:
        key += "-plain"
    if args.align:
        key += "-aligned"
    if args.plane:
        key += "-" + args.plane
        if args.height:
            key += f"-z{args.height:g}"
    if args.filter:
        key += "-" + args.filter
    if args.iterations:
        key += f"-i{args.iterations}"
    key += "-" + jax_devices[0].platform
    record = dict(
        case=key,
        commit=subprocess.check_output(
            ["git", "-C", CHECKOUT, "rev-parse", "HEAD"], text=True
        ).strip(),
        devices=[d.device_kind for d in jax_devices],
        seconds=seconds,
        method=args.method,
        arguments=vars(args),
        options=options,
        views=scan.projections.shape[0],
        tilt_deg=getattr(scan.geometry, "tilt", None),
        detector_center=list(scan.detector.center),
        shape_zyx=list(vol.shape),
        pitch_xyz=[grid.vx, grid.vy, grid.vz],
        center_xyz=list(grid.vol_center) if grid.vol_center is not None else [0, 0, 0],
        info={
            k: v
            for k, v in recon.info.items()
            if k
            in (
                "resolved_tv_weight",
                "effective_tv_weight",
                "effective_iterations",
                "termination",
                "backend",
                "filter",
                "method",
            )
        },
    )
    SCRATCH.mkdir(parents=True, exist_ok=True)
    RESULT.mkdir(parents=True, exist_ok=True)
    np.save(SCRATCH / (key + ".npy"), vol)
    (RESULT / (key + ".json")).write_text(
        json.dumps(record, indent=2, default=str) + "\n"
    )
    print(record, flush=True)
    if args.align and args.case in ("tem", "ruby") and args.method != "fbp":
        # The second method uses identical fitted poses and the same measured rays.
        t0 = time.perf_counter()
        matched = np.asarray(tj.reconstruct(scan, "fbp", grid=grid).volume, np.float32)
        fbp_s = time.perf_counter() - t0
        if not np.isfinite(matched).all():
            raise ValueError("Invalid matched FBP")
        label = key.replace("-" + args.method + "-", "-fbp-").replace(
            f"-i{args.iterations}", ""
        )
        np.save(SCRATCH / (label + ".npy"), matched)
        matched_record = dict(
            record,
            case=label,
            method="fbp",
            options={},
            info={},
            arguments=dict(vars(args), method="fbp", iterations=None),
            seconds=loaded - start + fbp_s,
            shared_preparation_s=loaded - start,
            reconstruction_s=fbp_s,
        )
        (RESULT / (label + ".json")).write_text(
            json.dumps(matched_record, indent=2, default=str) + "\n"
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("case", choices=["i13", "i12", "walnut", "tem", "ruby"])
    p.add_argument("method", choices=["fbp", "fourier", "fista", "cgls"])
    p.add_argument("--stride", type=int)
    p.add_argument("--plane", choices=["xy", "xz"], help="native-pitch K11 section")
    p.add_argument("--height", type=float, default=0, help="K11 xy plane height in µm")
    p.add_argument("--sign", type=int, choices=[-1, 1], default=1)
    p.add_argument(
        "--calibrated",
        action="store_true",
        help="use the published corrected walnut vectors",
    )
    p.add_argument(
        "--size", type=int, choices=[251, 501], default=251, help="walnut grid width"
    )
    p.add_argument("--align", action="store_true")
    p.add_argument(
        "--plain", action="store_true", help="omit ring correction in axial scans"
    )
    p.add_argument("--filter", choices=["ramp", "shepp-logan", "hann"])
    p.add_argument("--iterations", type=int)
    args = p.parse_args()
    if args.stride is None:
        args.stride = 3 if args.case == "walnut" else 1
    if args.plane and args.case not in ("tem", "ruby"):
        p.error("--plane is defined for K11 only")
    run(args)
