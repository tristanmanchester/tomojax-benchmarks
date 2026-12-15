"""What every worker shares: its spec, stage clocks, the plain reader, correction and writer.

A worker is started by ``run.py`` as ``python workers/<library>.py SPEC.json`` in the
library's own environment. The spec names the rows this worker owns, where to write
them and where to put its result. Libraries without a reader or a flat-field step of
their own use :func:`read_band` (one h5py hyperslab read, what a user would write)
and :func:`correct`; the worker records which it used. NumPy and h5py only.
"""

from __future__ import annotations

import functools
import json
import os
import resource
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import h5py
import numpy as np

KEY = "/entry/tomo_entry/instrument/detector/image_key"
THETA = "/entry/imaging/gts_theta"
DATA = "/entry/imaging/data"


class Spec:
    """The worker's instructions, read from the JSON file named on the command line."""

    def __init__(self, path: str):
        with open(path) as f:
            d = json.load(f)
        self.raw = d
        self.case = d["case"]
        self.scan = d["scan"]
        self.r0, self.r1 = d["rows"]  # absolute detector rows this worker reconstructs
        self.region_r0 = d["region_rows"][0]
        self.check_row = d["check_row"]
        self.out = d["out"]  # .npy volume (staged, TomoJAX pipeline) or an output folder
        self.header_len = d["header_len"]
        self.work = d["work"]  # this worker's folder: logs, slice, result
        self.threads = d["threads"]
        self.launched = d["launched_at"]
        self.band_rows = d["band_rows"]
        self.input = d["input"]  # the prepared input file this library reads, or the scan itself
        self.gpus = d["gpus"]
        self.params = dict(self.case["params"])
        self.clock = Clock()
        self.check_image = None
        self.result: dict = {"stages": self.clock.totals, "versions": {}, "notes": []}

    @property
    def px_mm(self) -> float:
        return self.scan["pixel_um"] * 1e-3

    @property
    def axis_col(self) -> float:
        """The rotation axis column, plus the case's ``shift`` when a convention is being checked."""
        return self.scan["axis_col"] + self.params.get("shift", 0.0)

    @property
    def axis_offset_px(self) -> float:
        """Axis column minus the detector middle, (cols - 1) / 2, in pixels."""
        return self.axis_col - (self.scan["cols"] - 1) / 2

    def bands(self):
        """[a, b) row bands of at most ``band_rows`` covering this worker's rows."""
        for a in range(self.r0, self.r1, self.band_rows):
            yield a, min(a + self.band_rows, self.r1)

    @property
    def holds_check_row(self) -> bool:
        return self.r0 <= self.check_row < self.r1

    def save_check_slice(self, image: np.ndarray) -> None:
        np.save(f"{self.work}/slice.npy", np.asarray(image, np.float32))

    def maybe_save_slice(self, volume: np.ndarray, a: int) -> None:
        """Save the check row's slice if band [a, a + len(volume)) holds it."""
        if a <= self.check_row < a + len(volume):
            self.check_image = np.array(volume[self.check_row - a], dtype=np.float32, copy=True)

    def finish(self) -> None:
        """Write this worker's result, peak host memory included, atomically."""
        if self.check_image is not None:
            self.save_check_slice(self.check_image)
        own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        kids = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        self.result["host_peak_gib"] = round(max(own, kids) / 2**20, 2)
        self.result["finished_at"] = time.time()
        tmp = f"{self.work}/result.json.tmp"
        with open(tmp, "w") as f:
            json.dump(self.result, f, indent=1)
        os.replace(tmp, f"{self.work}/result.json")


class Clock:
    """Seconds per stage, summed over bands; ``per_band`` keeps each band's times."""

    def __init__(self):
        self.totals: dict[str, float] = {}
        self.per_band: dict[str, list[float]] = {}

    @contextmanager
    def __call__(self, stage: str):
        t = time.perf_counter()
        yield
        dt = time.perf_counter() - t
        self.totals[stage] = round(self.totals.get(stage, 0.0) + dt, 3)
        self.per_band.setdefault(stage, []).append(round(dt, 3))


@functools.lru_cache(maxsize=None)
def layout(nxs: str) -> dict:
    """Where the frames are and which are which: sample, flat and dark index runs."""
    with h5py.File(nxs, "r") as f:
        key = f[KEY][()]
        theta = f[THETA][()]
        link = f.get(DATA, getlink=True)
    raw = os.path.join(os.path.dirname(nxs), link.filename)
    runs: dict[int, list[tuple[int, int]]] = {0: [], 1: [], 2: []}
    start = 0
    for i in range(1, len(key) + 1):
        if i == len(key) or key[i] != key[start]:
            runs[int(key[start])].append((start, i))
            start = i
    assert len(runs[0]) == 1, "sample views are not one run"
    return {
        "raw_file": raw,
        "raw_path": link.path,
        "samples": runs[0][0],
        "flats": runs[1],
        "darks": runs[2],
        "angles_deg": theta[key == 0].astype(np.float64),
        "key": key,
        "theta": theta,
    }


def read_band(path: str, a: int, b: int):
    """(sample counts, flats, darks) for detector rows [a, b): plain h5py reads.

    ``path`` is the row-band copy ``prepare.py`` makes (data exchange, chunked 8 rows
    deep), which h5py reads at file-system speed, or the DIAD scan itself, whose
    one-chunk-per-frame layout makes a band read 8,000 partial-chunk reads.
    """
    with h5py.File(path, "r") as f:
        if "exchange" in f:
            return f["/exchange/data"][:, a:b, :], f["/exchange/data_white"][:, a:b, :], f["/exchange/data_dark"][:, a:b, :]
    lay = layout(path)
    with h5py.File(lay["raw_file"], "r") as f:
        d = f[lay["raw_path"]]
        s0, s1 = lay["samples"]
        counts = d[s0:s1, a:b, :]
        flats = np.concatenate([d[x:y, a:b, :] for x, y in lay["flats"]])
        darks = np.concatenate([d[x:y, a:b, :] for x, y in lay["darks"]])
    return counts, flats, darks


def correct(counts, flats, darks, threads: int) -> np.ndarray:
    """-log((counts - dark) / (flat - dark)) with the mean flat and dark, float32, threaded."""
    dark = darks.mean(axis=0, dtype=np.float32)
    gain = np.maximum(flats.mean(axis=0, dtype=np.float32) - dark, 1e-6)
    out = np.empty(counts.shape, np.float32)

    def block(i):
        x = counts[i : i + 64].astype(np.float32)
        x -= dark
        x /= gain
        np.maximum(x, 1e-6, out=x)
        np.log(x, out=x)
        np.negative(x, out=out[i : i + 64])

    with ThreadPoolExecutor(threads) as pool:
        list(pool.map(block, range(0, len(counts), 64)))
    return out


class VolumeWriter:
    """Writes row bands of a float32 (rows, cols, cols) volume into the shared .npy file."""

    def __init__(self, spec: Spec):
        self.spec = spec
        self.fd = os.open(spec.out, os.O_WRONLY)
        self.next_row = spec.r0
        self.row_bytes = spec.scan["cols"] ** 2 * 4

    def write(self, volume: np.ndarray, a: int) -> None:
        """Rows [a, a + len(volume)) of the region, absolute detector row numbering."""
        if a != self.next_row or a + len(volume) > self.spec.r1:
            raise ValueError(f"unexpected output rows at {a}, expected {self.next_row}")
        self.next_row += len(volume)
        self.put(volume, a)

    def put(self, volume: np.ndarray, a: int) -> None:
        """Write a slab at its absolute row without moving this descriptor's file position."""
        data = np.ascontiguousarray(volume, np.float32)
        assert data.shape[1:] == (self.spec.scan["cols"],) * 2, data.shape
        assert self.spec.r0 <= a < a + len(data) <= self.spec.r1
        view = memoryview(data).cast("B")
        at = self.spec.header_len + (a - self.spec.region_r0) * self.row_bytes
        done = 0
        while done < len(view):
            done += os.pwrite(self.fd, view[done:], at + done)

    def close(self) -> None:
        if self.next_row != self.spec.r1:
            raise ValueError(f"incomplete volume at row {self.next_row}, expected {self.spec.r1}")
        os.fsync(self.fd)
        self.spec.result["durable_at"] = time.time()
        os.close(self.fd)


def fsync_tree(spec: Spec) -> None:
    """Flush every file under ``path`` to disk, so 'on disk' means the same for every library."""
    for root, _, files in os.walk(spec.out):
        for name in files:
            fd = os.open(os.path.join(root, name), os.O_RDONLY)
            os.fsync(fd)
            os.close(fd)
    spec.result["durable_at"] = time.time()


def check_h5_parts(spec: Spec, paths) -> None:
    """Check all slabs' dtype and extent, and keep the requested detector row."""
    rows = 0
    cols = spec.scan["cols"]
    for path in paths:
        with h5py.File(path, "r") as f:
            found = []
            f.visititems(lambda n, o: found.append(n) if isinstance(o, h5py.Dataset) and o.ndim == 3 else None)
            if len(found) != 1:
                raise ValueError(f"{path} contains {len(found)} volume datasets")
            d = f[found[0]]
            if d.dtype != np.float32 or d.shape[1:] != (cols, cols):
                raise ValueError(f"{path} has volume {d.shape} {d.dtype}")
            index = spec.check_row - spec.r0 - rows
            if spec.holds_check_row and 0 <= index < d.shape[0]:
                spec.save_check_slice(d[index])
            rows += d.shape[0]
    if rows != spec.r1 - spec.r0:
        raise ValueError(f"output contains {rows} rows, expected {spec.r1 - spec.r0}")
    spec.result["output_shape"] = [rows, cols, cols]


def run_logged(spec: Spec, cmd: list[str], name: str, **kw) -> None:
    """Run a library's command line, its output in the worker folder; raise if it fails."""
    import subprocess

    spec.result["command"] = " ".join(cmd)
    with open(f"{spec.work}/{name}.log", "w") as log:
        code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, **kw).returncode
    if code:
        with open(f"{spec.work}/{name}.log", errors="replace") as log:
            tail = log.read()[-3000:]
        raise RuntimeError(f"{name} exited with {code}:\n{tail}")


def main(run) -> None:
    """Start a worker: time its imports from launch, run it, write its result."""
    spec = Spec(sys.argv[1])
    spec.result["started_at"] = time.time()
    # Interpreter start, environment and library imports (the worker imports at the top).
    spec.clock.totals["startup"] = round(spec.result["started_at"] - spec.launched, 3)
    run(spec)
    spec.result["band_times"] = spec.clock.per_band
    spec.finish()
