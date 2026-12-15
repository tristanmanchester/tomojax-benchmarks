"""TIGRE: ``algorithms.fbp`` on a parallel geometry, on the GPUs it is given.

TIGRE splits its own work over every GPU it can see (``GpuIds``): one GPU per process
for the ``tigre`` cases, all of the case's GPUs in one process for ``tigre-native``.

TIGRE has no reader or flat-field step, so the shared h5py read and NumPy correction
are used.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from importlib.metadata import version  # noqa: E402

import numpy as np  # noqa: E402
import tigre  # noqa: E402
import tigre.algorithms as algs  # noqa: E402
from tigre.utilities.gpu import GpuIds  # noqa: E402

from common import VolumeWriter, correct, layout, main, read_band  # noqa: E402

# TIGRE's detector u axis runs against the frame's columns, so the axis' offset from the
# detector middle enters offDetector negated (the band16 probes: 0.9999 against 0.61).
SIGN = -1.0


def run(spec):
    spec.result["versions"] = {"tigre": version("tigre")}
    spec.result["notes"].append("read: shared h5py on the row-band copy; correct: shared NumPy")
    n, px = spec.scan["cols"], spec.px_mm
    angles = np.deg2rad(layout(spec.scan["nxs"])["angles_deg"]).astype(np.float32)
    gpuids = GpuIds()
    if len(gpuids) != spec.gpus:
        raise RuntimeError(f"TIGRE sees {len(gpuids)} GPUs, the case has {spec.gpus}")
    spec.result["notes"].append(f"TIGRE gpuids: {len(gpuids)} device(s)")
    out = VolumeWriter(spec)
    for a, b in spec.bands():
        geo = tigre.geometry(mode="parallel", nVoxel=np.array([b - a, n, n]), default=True)
        geo.nDetector = np.array([b - a, n])
        geo.dDetector = np.array([px, px])
        geo.sDetector = geo.nDetector * geo.dDetector
        geo.dVoxel = np.array([px, px, px])
        geo.sVoxel = geo.nVoxel * geo.dVoxel
        geo.offOrigin = np.array([0.0, 0.0, 0.0])
        geo.offDetector = np.array([0.0, SIGN * spec.axis_offset_px * px])
        with spec.clock("read"):
            counts, flats, darks = read_band(spec.input, a, b)
        with spec.clock("correct"):
            proj = correct(counts, flats, darks, spec.threads)
            del counts
        with spec.clock("recon"):
            volume = algs.fbp(proj, geo, angles, filter="ram_lak", gpuids=gpuids)
        with spec.clock("write"):
            out.write(volume, a)
        spec.maybe_save_slice(volume, a)
        del proj, volume
    with spec.clock("write"):
        out.close()


main(run)
