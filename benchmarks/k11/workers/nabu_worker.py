"""Nabu: the ``nabu`` command line with FBP or HBP (hierarchical backprojection), reading the zero-copy NXtomo file over the raw frames."""

import glob
import os
import re
import shutil
import sys
from importlib.metadata import version

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import fsync_tree, main, check_h5_parts, run_logged  # noqa: E402

CONF = """[dataset]
location = {input}
[preproc]
flatfield = 1
take_logarithm = 1
[phase]
method = none
[reconstruction]
method = {method}
rotation_axis_position = {axis:.4f}
fbp_filter_type = ramlak
enable_halftomo = 0
start_z = {z0}
end_z = {z1}
[output]
location = {out}
file_prefix = rec
file_format = hdf5
overwrite_results = 1
"""


def run(spec):
    spec.result["versions"] = {"nabu": version("nabu")}
    os.makedirs(spec.out, exist_ok=True)
    # Nabu stores reduced flats and darks beside the NXtomo file. A private
    # metadata copy keeps calibration work inside each repeat and avoids races.
    source = shutil.copyfile(spec.input, os.path.join(spec.work, os.path.basename(spec.input)))
    conf = f"{spec.work}/nabu.conf"
    with open(conf, "w") as f:
        # Nabu's axis is a column with pixel centres at 0, 1, ...; end_z is inclusive.
        f.write(CONF.format(method=spec.case["method"].upper(), input=source, axis=spec.axis_col, z0=spec.r0, z1=spec.r1 - 1, out=spec.out))
    nabu = os.path.join(os.path.dirname(sys.executable), "nabu")
    # Nabu starts worker processes: run it from its own command, in the worker folder.
    with spec.clock("pipeline"):
        run_logged(spec, [nabu, conf], "nabu", cwd=spec.work)
    with spec.clock("sync"):
        fsync_tree(spec)
    with open(f"{spec.work}/nabu.log", errors="replace") as f:
        reads = [float(s) for s in re.findall(r"Read subvolume \S+ \S+ \S+ in ([0-9.]+) s", f.read())]
    spec.result["reported"] = {"read": round(sum(reads), 2)}
    parts = sorted(glob.glob(f"{spec.out}/rec/rec_*.hdf5"))
    check_h5_parts(spec, parts)


main(run)
