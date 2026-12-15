"""Reconstruct the original scan with ``tomojax reconstruct INPUT -o volume.nxs``.

The command line writes the volume into a NeXus file without mapping it, the route
TomoJAX's documentation gives for large volumes. Its imports run inside the pipeline
interval.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import Spec, check_h5_parts, fsync_tree, main, run_logged  # noqa: E402


def run(spec: Spec) -> None:
    """Run the command line, flush the file, and read the check slice from disk."""
    os.makedirs(spec.out, exist_ok=True)
    volume = f"{spec.out}/volume.nxs"
    command = [str(Path(sys.executable).with_name("tomojax")), "reconstruct", spec.input, "-o", volume]
    method, _, response = spec.case["method"].partition("-")
    command += ["--method", method, "--progress", "none"] + (["--filter", response] if response else [])
    if (spec.r0, spec.r1) != (0, spec.scan["rows"]):
        command += ["--slices", f"{spec.r0}:{spec.r1}"]
    with spec.clock("pipeline"):
        run_logged(spec, command, "cli")
    fsync_tree(spec)
    check_h5_parts(spec, [volume])
    from importlib.metadata import version

    spec.result["versions"] = {"tomojax": version("tomojax"), "jax": version("jax")}
    spec.result["notes"].append("The pipeline is the command line from launch to exit; the file is fsynced after.")


if __name__ == "__main__":
    main(run)
