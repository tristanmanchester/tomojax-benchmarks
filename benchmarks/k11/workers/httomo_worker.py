"""httomo: Diamond's pipeline runner, its own loader, GPU flat-field and log, then FBP or LPRec.

Several GPUs run under MPI, one rank per GPU, as httomo's documentation describes.
"""

import glob
import os
import re
import sys
from importlib.metadata import version

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import h5py  # noqa: E402
import numpy as np  # noqa: E402

from common import fsync_tree, main, run_logged  # noqa: E402

METHODS = {"fbp": "FBP3d_tomobar", "lprec": "LPRec3d_tomobar"}
PIPELINE = """- method: standard_tomo
  module_path: httomo.data.hdf.loaders
  parameters:
    data_path: /entry/imaging/data
    image_key_path: /entry/tomo_entry/instrument/detector/image_key
    rotation_angles:
      data_path: /entry/imaging/gts_theta
    preview:
      detector_y:
        start: {z0}
        stop: {z1}
- method: dark_flat_field_correction
  module_path: httomolibgpu.prep.normalize
  parameters:
    flats_multiplier: 1.0
    darks_multiplier: 1.0
    upper_bound: null
    lower_bound: null
    clipping_warning: false
- method: minus_log
  module_path: httomolibgpu.prep.normalize
  parameters: {{}}
- method: {method}
  module_path: httomolibgpu.recon.algorithm
  parameters:
    center: {axis:.4f}
    detector_pad: false
    filter_freq_cutoff: 1.0{filter_param}
    recon_size: null
    recon_mask_radius: 0.95
"""


def run(spec):
    # Loading Diamond's module overrides CuPy's cache directory.
    os.environ["CUPY_CACHE_DIR"] = os.path.join(os.environ["XDG_CACHE_HOME"], "cupy")
    spec.result["versions"] = {"httomo": version("httomo"), "httomolibgpu": version("httomolibgpu")}
    spec.result["notes"].append("cutoff 1.0; LPRec explicitly uses filter_type=ramp")
    spec.result["filter"] = "ramp" if spec.case["method"] == "lprec" else "FBP cutoff 1.0"
    os.makedirs(spec.out, exist_ok=True)
    pipeline = f"{spec.work}/pipeline.yaml"
    with open(pipeline, "w") as f:
        filter_param = "\n    filter_type: ramp" if spec.case["method"] == "lprec" else ""
        f.write(PIPELINE.format(filter_param=filter_param, z0=spec.r0, z1=spec.r1, method=METHODS[spec.case["method"]], axis=spec.axis_col))
    # Without a host-memory limit httomo keeps full intermediate stacks in RAM,
    # including the buffers used to redistribute projections across MPI ranks.
    host_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    rank_budget = int(0.9 * host_bytes / max(1, spec.gpus))
    if "HTTOMO_MAX_RANK_GIB" in os.environ:
        rank_budget = min(rank_budget, int(os.environ["HTTOMO_MAX_RANK_GIB"]) * 2**30)
    cmd = [sys.executable, "-m", "httomo", "run", spec.input, pipeline, spec.out,
           "--max-memory", str(rank_budget), "--reslice-dir", spec.work,
           "--output-folder-name", "run", "--recon-filename-stem", "rec",
           "--monitor", "summary", "--monitor-output", f"{spec.work}/monitor.txt"]
    # Launch even a singleton rank through this build's MPI runtime inside srun.
    cmd = ["mpirun", "-np", str(spec.gpus), "--oversubscribe", "--bind-to", "none", "--mca", "btl", "^openib", *cmd]
    with spec.clock("pipeline"):
        run_logged(spec, cmd, "httomo")
    with spec.clock("sync"):
        fsync_tree(spec)
    with open(f"{spec.work}/monitor.txt", errors="replace") as f:
        summary = f.read()
    seconds = {name.strip(): float(t) for name, t in re.findall(r"^\s*([A-Za-z0-9_ ]+?)\s*:\s*([0-9.]+)s", summary, re.M)}
    # httomo's own split, summed over MPI ranks when there are several.
    spec.result["reported"] = {
        "read": seconds.get("Total sources time"),
        "correct": sum(seconds.get(k, 0.0) for k in ("dark_flat_field_correction", "minus_log", "data_checker")),
        "recon": seconds.get(METHODS[spec.case["method"]]),
        "write": seconds.get("save_intermediate_data"),
        "summed_over_ranks": spec.gpus,
        "monitor_summary": summary[-4000:],
    }
    (path,) = glob.glob(f"{spec.out}/**/rec.h5", recursive=True)
    with h5py.File(path, "r") as f:
        found = []
        f.visititems(lambda n, o: found.append(n) if isinstance(o, h5py.Dataset) and o.ndim == 3 else None)
        d = f[found[0]]
        # The detector-row axis is the one as long as the region.
        axis = d.shape.index(spec.r1 - spec.r0)
        if tuple(n for i, n in enumerate(d.shape) if i != axis) != (spec.scan["cols"],) * 2:
            raise ValueError(f"unexpected reconstruction shape {d.shape}")
        index = [slice(None)] * 3
        index[axis] = spec.check_row - spec.r0
        if d.dtype != np.float32:
            raise ValueError(f"expected float32 output, got {d.dtype}")
        spec.save_check_slice(np.asarray(d[tuple(index)]))
        spec.result["output_shape"] = list(d.shape)


main(run)
