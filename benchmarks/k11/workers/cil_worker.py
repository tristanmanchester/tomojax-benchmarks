"""CIL: its Normaliser and TransmissionAbsorptionConverter, then ``recon.FBP`` (TIGRE backend).

CIL has no reader for this file, so the shared h5py read is used.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cil  # noqa: E402
import numpy as np  # noqa: E402
from cil.framework import AcquisitionData, AcquisitionGeometry  # noqa: E402
from cil.processors import Normaliser, TransmissionAbsorptionConverter  # noqa: E402
from cil.recon import FBP  # noqa: E402
from cil.utilities import multiprocessing as cil_mp  # noqa: E402

from common import VolumeWriter, layout, main, read_band  # noqa: E402

# CIL's horizontal axis runs with the frame's columns (slice agreement 0.9999).
SIGN = 1.0


def run(spec):
    spec.result["versions"] = {"cil": cil.version.version}
    spec.result["notes"].append("read: shared h5py on the row-band copy; FBP backend: tigre (CIL's default)")
    # CIL's default is half the machine's cores, more than a shared node's allocation.
    cil_mp.NUM_THREADS = spec.threads
    n = spec.scan["cols"]
    angles = layout(spec.scan["nxs"])["angles_deg"]
    out = VolumeWriter(spec)
    for a, b in spec.bands():
        ag = (
            AcquisitionGeometry.create_Parallel3D()
            .set_panel([n, b - a], pixel_size=spec.scan["pixel_um"])
            .set_angles(angles, angle_unit="degree")
        )
        ag.set_centre_of_rotation(SIGN * spec.axis_offset_px, distance_units="pixels")
        ag.set_labels(["angle", "vertical", "horizontal"])
        with spec.clock("read"):
            counts, flats, darks = read_band(spec.input, a, b)
        with spec.clock("correct"):
            data = AcquisitionData(counts.astype(np.float32), geometry=ag, deep_copy=False)
            del counts
            data = Normaliser(flat_field=flats.mean(axis=0), dark_field=darks.mean(axis=0))(data)
            data = TransmissionAbsorptionConverter()(data)
            data.reorder("tigre")
        with spec.clock("recon"):
            volume = FBP(data, backend="tigre").run(verbose=0).as_array()
        with spec.clock("write"):
            out.write(volume, a)
        spec.maybe_save_slice(volume, a)
        del data, volume
    with spec.clock("write"):
        out.close()


main(run)
