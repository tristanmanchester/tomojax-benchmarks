"""TomoPy: its own normalize and minus_log, then ``recon(algorithm="gridrec")`` on the CPU.

TomoPy's documented reader (dxchange) is not installed in Diamond's environment, so the
shared h5py read is used.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np  # noqa: E402
import tomopy  # noqa: E402

from common import VolumeWriter, layout, main, read_band  # noqa: E402

# The independent Gaussian test fixes the output-grid offset. Pass the physical
# detector column here and apply that separate offset only in the slice comparison.


def run(spec):
    spec.result["versions"] = {"tomopy": tomopy.__version__}
    spec.result["notes"].append("read: shared h5py on the row-band copy; CPU only, all allocated cores")
    theta = np.deg2rad(layout(spec.scan["nxs"])["angles_deg"])
    centre = spec.axis_col
    out = VolumeWriter(spec)
    for a, b in spec.bands():
        with spec.clock("read"):
            counts, flats, darks = read_band(spec.input, a, b)
        with spec.clock("correct"):
            proj = tomopy.normalize(counts, flats, darks, ncore=spec.threads)
            del counts
            tomopy.minus_log(proj, ncore=spec.threads, out=proj)
        with spec.clock("recon"):
            volume = tomopy.recon(proj, theta, center=centre, algorithm="gridrec", filter_name="ramlak", ncore=spec.threads)
        with spec.clock("write"):
            out.write(volume, a)
        spec.maybe_save_slice(volume, a)
        del proj, volume
    with spec.clock("write"):
        out.close()


main(run)
