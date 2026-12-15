"""LEAP: ``FBP`` on a parallel-beam geometry, with LEAP's own flat-field and log step.

LEAP has no reader for this file, so the shared h5py read is used. LEAP splits its own
work over the GPUs given to ``set_gpus``: one per process for the ``leap`` cases, all of
the case's GPUs in one process for ``leap-native``.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
from importlib.metadata import version  # noqa: E402
from leap_preprocessing_algorithms import makeAttenuationRadiographs  # noqa: E402
from leapctype import tomographicModels  # noqa: E402

from common import VolumeWriter, layout, main, read_band  # noqa: E402


def run(spec):
    spec.result["versions"] = {"leapct": version("leapct")}
    spec.result["notes"].append("read: shared h5py on the row-band copy; correct: LEAP makeAttenuationRadiographs")
    spec.result["notes"].append(f"LEAP set_gpus: {spec.gpus} device(s)")
    n, px = spec.scan["cols"], spec.px_mm
    angles = layout(spec.scan["nxs"])["angles_deg"].astype(np.float32)
    out = VolumeWriter(spec)
    for a, b in spec.bands():
        leapct = tomographicModels()
        leapct.set_gpus(list(range(spec.gpus)))
        # centerCol: the detector column of the ray through the rotation axis.
        leapct.set_parallelbeam(len(angles), b - a, n, px, px, (b - a - 1) / 2, spec.axis_col, angles)
        leapct.set_volume(n, n, b - a, px, px)
        with spec.clock("read"):
            counts, flats, darks = read_band(spec.input, a, b)
        with spec.clock("correct"):
            g = counts.astype(np.float32)
            del counts
            air = np.ascontiguousarray(flats.mean(axis=0, dtype=np.float32))
            dark = np.ascontiguousarray(darks.mean(axis=0, dtype=np.float32))
            makeAttenuationRadiographs(leapct, g, air, dark)
        with spec.clock("recon"):
            volume = leapct.FBP(g)
        with spec.clock("write"):
            out.write(volume, a)
        spec.maybe_save_slice(volume, a)
        del g, volume, leapct
    with spec.clock("write"):
        out.close()


main(run)
