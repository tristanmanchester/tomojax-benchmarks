"""Reconstruct the original scan through TomoJAX's public Python API."""

import os
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jax  # noqa: E402
import numpy as np  # noqa: E402
import tomojax as tj  # noqa: E402
from common import Spec, layout, main  # noqa: E402


def run(spec: Spec) -> None:
    """Open, reconstruct, flush, and read the check slice from disk."""
    metadata = spec.scan
    detector = tj.Detector(
        metadata["cols"],
        metadata["rows"],
        metadata["pixel_um"],
        metadata["pixel_um"],
        center=(-spec.axis_offset_px * metadata["pixel_um"], 0.0),
    )
    slices = None if (spec.r0, spec.r1) == (0, metadata["rows"]) else range(spec.r0, spec.r1)
    profile = nullcontext()
    if os.environ.get("TOMOJAX_PROFILE_STAGES") == "1":
        from tomojax_stages import measure

        profile = measure(spec)
    with spec.clock("pipeline"), profile:
        with spec.clock("open_scan"):
            scan = tj.load(spec.input, angles=layout(spec.input)["angles_deg"], detector=detector)
        output = np.lib.format.open_memmap(spec.out, mode="r+")
        # "fourier-ramp": the Fourier inverse with FBP's ramp detector response (filter="ramp").
        method, _, response = spec.case["method"].partition("-")
        recon = tj.reconstruct(scan, method, slices=slices, out=output, filter=response or None)
        with spec.clock("flush"):
            output.flush()
            with Path(spec.out).open("rb+") as file:
                os.fsync(file.fileno())
                spec.result["durable_at"] = time.time()

    expected = (spec.r1 - spec.r0, metadata["cols"], metadata["cols"])
    if recon.volume.shape != expected or not np.shares_memory(output, recon.volume):
        raise ValueError(f"expected reconstruction directly into the {expected} output memmap")
    disk_volume = np.load(spec.out, mmap_mode="r")
    if spec.holds_check_row:
        row = spec.check_row - spec.region_r0
        np.testing.assert_array_equal(disk_volume[row], recon.volume[row])
        spec.save_check_slice(disk_volume[row])
    if not np.isfinite(disk_volume[:, 13::509, 29::503]).all():
        raise ValueError("non-finite sample in the written volume")
    commit = subprocess.run(
        ["git", "-C", str(Path(tj.__file__).resolve().parent), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    spec.result.update(
        versions={
            "tomojax": tj.__version__,
            "commit": commit.stdout.strip(),
            "jax": jax.__version__,
        },
        output_shape=list(expected),
        backend=recon.info.get("backend"),
        placement=recon.info["placement"],
        config={"exterior": recon.info["config"].exterior},
        truncation=recon.info.get("truncation"),
        corrections=[step.name for step in scan.corrections],
    )
    spec.result["notes"].append("The pipeline includes the scan open, slab writes and final flush.")


if __name__ == "__main__":
    main(run)
