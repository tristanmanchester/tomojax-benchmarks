"""tomocupy: the ``tomocupy recon`` command line on a copy of the scan chunked by row band.

tomocupy reads eight-row bands of every view; on DIAD's one-chunk-per-frame layout that
is 43-56 minutes of small reads, so it reads the copy ``prepare.py`` makes (whose cost
is reported separately).
"""

import os
import sys
from importlib.metadata import version

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import h5py
import numpy as np

from common import fsync_tree, main, run_logged  # noqa: E402

# The independent Gaussian test fixes the output-grid offset. Pass the physical
# detector column here and apply that separate offset only in the slice comparison.


def run(spec):
    spec.result["versions"] = {"tomocupy": version("tomocupy")}
    os.makedirs(spec.out, exist_ok=True)
    stem = f"{spec.out}/rec"
    method, _, window = spec.case["method"].partition("-")
    cmd = [
        os.path.join(os.path.dirname(sys.executable), "tomocupy"), "recon",
        "--file-name", spec.input,
        "--reconstruction-type", "full",
        "--reconstruction-algorithm", method,
        "--rotation-axis", f"{spec.axis_col:.4f}",
        "--fbp-filter", window or "ramp",
        "--start-row", str(spec.r0), "--end-row", str(spec.r1),
        "--save-format", "h5",
        "--out-path-name", stem,
        "--logs-home", spec.work,
    ]
    # Chunk sizes: tomocupy's own advice is larger sinogram chunks on larger GPUs.
    if "nsino" in spec.params:
        cmd += ["--nsino-per-chunk", str(spec.params["nsino"])]
    spec.result["nsino_per_chunk"] = spec.params.get("nsino", 8)
    with spec.clock("pipeline"):
        run_logged(spec, cmd, "tomocupy")
    with spec.clock("sync"):
        fsync_tree(spec)
    # The CLI pads the last backing file to a whole chunk. Its virtual
    # dataset specifies which rows belong to the requested reconstruction.
    with h5py.File(f"{stem}.h5", "r") as f:
        d = f["/exchange/data"]
        cols = spec.scan["cols"]
        if d.shape[1:] != (cols, cols) or d.dtype != np.float32:
            raise ValueError(f"unexpected virtual volume {d.shape} {d.dtype}")
        next_row = spec.r0
        for mapping in sorted(d.virtual_sources(), key=lambda m: m.vspace.get_select_bounds()[0]):
            lo, hi = mapping.vspace.get_select_bounds()
            if lo != (next_row, 0, 0) or hi[1:] != (cols - 1, cols - 1):
                raise ValueError(f"unexpected tomocupy mapping {lo} through {hi}")
            with h5py.File(os.path.join(spec.out, mapping.file_name), "r") as part:
                slab = part[mapping.dset_name]
                if slab.dtype != np.float32 or slab.shape[1:] != (cols, cols) or slab.shape[0] < hi[0] - lo[0] + 1:
                    raise ValueError(f"incomplete tomocupy part {slab.shape} {slab.dtype}")
            next_row = hi[0] + 1
        if next_row != spec.r1:
            raise ValueError(f"tomocupy mapped through {next_row}, expected {spec.r1}")
        if spec.holds_check_row:
            spec.save_check_slice(d[spec.check_row])
        spec.result["output_shape"] = [next_row - spec.r0, cols, cols]


main(run)
