"""ASTRA: ``FBP_CUDA`` slice by slice, as its documentation shows for parallel beam.

ASTRA has no reader or flat-field step, so the shared h5py read and NumPy correction
are used.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import astra  # noqa: E402
import numpy as np  # noqa: E402

from common import VolumeWriter, correct, layout, main, read_band  # noqa: E402


def run(spec):
    spec.result["versions"] = {"astra": astra.__version__}
    spec.result["notes"].append("read: shared h5py on the row-band copy; correct: shared NumPy")
    n = spec.scan["cols"]
    rad = np.deg2rad(layout(spec.scan["nxs"])["angles_deg"])
    # parallel_vec: ray direction, detector centre, detector u step, per view.
    vec = np.zeros((len(rad), 6))
    vec[:, 0], vec[:, 1] = np.sin(rad), -np.cos(rad)
    vec[:, 4], vec[:, 5] = np.cos(rad), np.sin(rad)
    vec[:, 2:4] = -spec.axis_offset_px * vec[:, 4:6]
    proj_geom = astra.create_proj_geom("parallel_vec", n, vec)
    vol_geom = astra.create_vol_geom(n, n)
    out = VolumeWriter(spec)
    for a, b in spec.bands():
        with spec.clock("read"):
            counts, flats, darks = read_band(spec.input, a, b)
        with spec.clock("correct"):
            sino = correct(counts, flats, darks, spec.threads)
            del counts
        with spec.clock("recon"):
            volume = np.empty((b - a, n, n), np.float32)
            sid = astra.data2d.create("-sino", proj_geom)
            rid = astra.data2d.create("-vol", vol_geom)
            cfg = astra.astra_dict("FBP_CUDA")
            cfg.update(ProjectionDataId=sid, ReconstructionDataId=rid)
            cfg["option"] = {"FilterType": "ram-lak"}
            aid = astra.algorithm.create(cfg)
            try:
                for r in range(b - a):
                    astra.data2d.store(sid, np.ascontiguousarray(sino[:, r, :]))
                    astra.algorithm.run(aid)
                    volume[r] = astra.data2d.get(rid)
            finally:
                astra.algorithm.delete(aid)
                astra.data2d.delete([sid, rid])
        with spec.clock("write"):
            out.write(volume, a)
        spec.maybe_save_slice(volume, a)
        del sino, volume
    with spec.clock("write"):
        out.close()


main(run)
