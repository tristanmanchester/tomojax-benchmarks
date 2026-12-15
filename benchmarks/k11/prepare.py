"""Inputs some libraries need in a layout of their own, made once per scan and timed.

    python prepare.py SCAN_NAME KIND OUT_PATH RESULT_JSON

``rowbands``: a real data-exchange copy chunked (500 views, 8 rows, all columns), the
band tomocupy reads; the scan is read with 32 positional readers, then written.
``nxtomo``: a zero-copy NXtomo file of virtual datasets over the row-band copy, for Nabu
(both dark sets are contiguous, so Nabu sees one calibration group).
Both are written to a temporary name and renamed, so a half-made input never counts.
"""

import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np

from cases import H, SCANS
from common import layout


def rowbands_path(scan):
    return f"{H}/inputs/{scan.name}_rowbands.h5"


def rowbands(scan, path):
    lay = layout(scan.nxs)
    with h5py.File(lay["raw_file"], "r") as h5:
        d = h5[lay["raw_path"]]
        n, rows, cols = d.shape
        offsets = [d.id.get_chunk_info_by_coord((i, 0, 0)).byte_offset for i in range(n)]
    t = time.time()
    raw = np.empty((n, rows, cols), np.uint16)
    fd = os.open(lay["raw_file"], os.O_RDONLY)

    def one(i):
        view, done = memoryview(raw[i]).cast("B"), 0
        while done < len(view):
            done += os.preadv(fd, [view[done:]], offsets[i] + done)

    with ThreadPoolExecutor(32) as pool:
        list(pool.map(one, range(n)))
    os.close(fd)
    read_s = time.time() - t
    key = lay["key"]
    t = time.time()
    with h5py.File(path, "w") as f:
        s0, s1 = lay["samples"]
        sample = raw[s0:s1]  # a view: the sample frames are one run
        d = f.create_dataset("/exchange/data", sample.shape, np.uint16, chunks=(500, 8, cols))
        for r in range(0, rows, 8):
            d[:, r:r + 8, :] = sample[:, r:r + 8, :]
        f["/exchange/data_white"] = raw[key == 1]
        f["/exchange/data_dark"] = raw[key == 2]
        f["/exchange/theta"] = lay["angles_deg"]
    fd = os.open(path, os.O_RDONLY)
    os.fsync(fd)
    os.close(fd)
    return {"read_s": round(read_s, 1), "write_s": round(time.time() - t, 1), "bytes": os.path.getsize(path)}


def nxtomo(scan, path):
    """NXtomo over the row-band copy: flats, then darks, then the sample views, no data copied."""
    t = time.time()
    copy = rowbands_path(scan)
    with h5py.File(copy, "r") as c:
        parts = [(name, c[f"/exchange/{name}"].shape) for name in ("data_white", "data_dark", "data")]
        dtype = c["/exchange/data"].dtype
        theta = c["/exchange/theta"][()]
    n = sum(shape[0] for _, shape in parts)
    rows, cols = parts[0][1][1:]
    nf, nd = parts[0][1][0], parts[1][1][0]
    # The virtual stack puts both dark sets together as one group.
    key = np.concatenate([np.full(nf, 1), np.full(nd, 2), np.zeros(len(theta))]).astype("int32")
    angles = np.concatenate([np.full(nf + nd, theta[0]), theta])
    with h5py.File(path, "w") as f:
        entry = f.create_group("entry")
        entry.attrs["NX_class"] = "NXentry"
        entry["definition"] = "NXtomo"
        inst = entry.create_group("instrument")
        inst.attrs["NX_class"] = "NXinstrument"
        det = inst.create_group("detector")
        det.attrs["NX_class"] = "NXdetector"
        vl = h5py.VirtualLayout(shape=(n, rows, cols), dtype=dtype)
        at = 0
        for name, shape in parts:
            vl[at : at + shape[0]] = h5py.VirtualSource(copy, f"/exchange/{name}", shape=shape)
            at += shape[0]
        det.create_virtual_dataset("data", vl, fillvalue=0)
        det["data"].attrs["interpretation"] = "image"
        det["image_key"] = key
        det["image_key_control"] = key
        for axis in ("x_pixel_size", "y_pixel_size"):
            det[axis] = scan.pixel_um * 1e-6
            det[axis].attrs["units"] = "m"
        sample = entry.create_group("sample")
        sample.attrs["NX_class"] = "NXsample"
        sample["rotation_angle"] = angles
        sample["rotation_angle"].attrs["units"] = "degree"
        data = entry.create_group("data")
        data.attrs["NX_class"] = "NXdata"
        data.attrs["signal"] = "data"
        data["data"] = h5py.SoftLink("/entry/instrument/detector/data")
        data["rotation_angle"] = h5py.SoftLink("/entry/sample/rotation_angle")
        data["image_key"] = h5py.SoftLink("/entry/instrument/detector/image_key")
    return {"write_s": round(time.time() - t, 2), "bytes": os.path.getsize(path), "over": copy}


if __name__ == "__main__":
    name, kind, path, result = sys.argv[1:5]
    tmp = f"{path}.{os.environ.get('SLURM_JOB_ID', os.getpid())}.tmp"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = {"rowbands": rowbands, "nxtomo": nxtomo}[kind](SCANS[name], tmp)
    os.replace(tmp, path)
    out |= {"scan": name, "kind": kind, "path": path, "node": os.uname().nodename,
            "slurm_job": os.environ.get("SLURM_JOB_ID"), "date": time.strftime("%Y-%m-%d %H:%M")}
    os.makedirs(os.path.dirname(result), exist_ok=True)
    with open(result + ".tmp", "w") as f:
        json.dump(out, f, indent=1)
    os.replace(result + ".tmp", result)
    print(json.dumps(out))
