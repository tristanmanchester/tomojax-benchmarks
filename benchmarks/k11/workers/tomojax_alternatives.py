"""Diagnostic-only TomoJAX launches for testing a single change at a time."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import h5py  # noqa: E402
import numpy as np  # noqa: E402
from common import Spec, layout  # noqa: E402


def native(spec: Spec, detector: dict, angles: np.ndarray, slices: range | None) -> None:
    """Use the documented JSONL path to reconstruct straight to NeXus."""
    path = Path(spec.work) / "diagnostic.nxs"
    angles_path = path.with_name("angles.npy")
    np.save(angles_path, angles)
    t0 = time.time()
    args = [str(Path(sys.executable).with_name("tomojax")), "serve"]
    with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as worker:

        def read():
            line = worker.stdout.readline()
            if not line:
                raise RuntimeError(f"TomoJAX executor closed its output, status {worker.poll()}")
            return json.loads(line)

        def request(rid, command):
            worker.stdin.write(json.dumps({"id": rid, "command": command}) + "\n")
            worker.stdin.flush()
            while (reply := read())["type"] == "progress":
                pass
            if reply["type"] != "result" or reply["request"] != rid:
                raise RuntimeError(reply)
            return reply

        try:
            ready = read()
            if ready["type"] != "ready":
                raise RuntimeError(ready)
            spec.clock.totals["startup"] = round(time.time() - t0, 3)
            with spec.clock("open_scan"):
                opened = request(
                    "open",
                    {
                        "type": "open",
                        "kind": "scan",
                        "path": spec.input,
                        "angles": {"type": "npy", "path": str(angles_path)},
                        "detector": detector,
                    },
                )
            operation = {
                "type": "reconstruct",
                "method": spec.case["method"],
                "path": str(path),
                "source": {
                    "type": "member",
                    "handle": opened["result"]["value"]["handle"],
                    "member": "self",
                },
            }
            if slices is not None:
                operation["slices"] = {"type": "range", "start": slices.start, "stop": slices.stop}
            with spec.clock("pipeline"):
                request("reconstruct", {"type": "run", "operation": operation})
                with spec.clock("flush"), path.open("r+b") as stream:
                    os.fsync(stream.fileno())
                    spec.result["durable_at"] = time.time()
            spec.result["worker_launch_s"] = round(spec.result["durable_at"] - t0, 3)
            request("shutdown", {"type": "shutdown"})
        finally:
            worker.stdin.close()
    with h5py.File(path, "r") as f:
        volumes = []
        f.visititems(
            lambda name, d: volumes.append(name)
            if isinstance(d, h5py.Dataset) and d.ndim == 3
            else None
        )
        if len(volumes) != 1:
            raise ValueError(f"expected one NeXus volume, got {volumes}")
        volume = f[volumes[0]]
        expected = (spec.r1 - spec.r0, detector["nu"], detector["nu"])
        if volume.shape != expected or volume.dtype != np.float32:
            raise ValueError(f"unexpected volume shape or dtype: {volume.shape}, {volume.dtype}")
        if spec.holds_check_row:
            spec.save_check_slice(volume[spec.check_row - spec.r0])
    path.unlink()


def main() -> None:
    """Run one case spec with zero exterior, held projections, or direct NeXus output."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", type=Path)
    args = parser.parse_args()
    spec = Spec(str(args.spec))
    variant = os.environ["TOMOJAX_DIAGNOSTIC_VARIANT"]
    spec.result["variant"] = variant
    spec.result["started_at"] = time.time()
    spec.clock.totals["startup"] = round(spec.result["started_at"] - spec.launched, 3)
    meta = spec.scan
    detector = dict(
        nu=meta["cols"],
        nv=meta["rows"],
        du=meta["pixel_um"],
        dv=meta["pixel_um"],
        center=(-spec.axis_offset_px * meta["pixel_um"], 0.0),
    )
    slices = None if (spec.r0, spec.r1) == (0, meta["rows"]) else range(spec.r0, spec.r1)
    angles = layout(spec.input)["angles_deg"]
    if variant == "native":
        native(spec, detector, angles, slices)
    else:
        import tomojax as tj
        from tomojax.recon import FBPConfig, FourierConfig

        with spec.clock("pipeline"):
            with spec.clock("open_scan"):
                scan = tj.load(spec.input, angles=angles, detector=tj.Detector(**detector))
            output = np.lib.format.open_memmap(spec.out, mode="r+")
            method = spec.case["method"]
            kwargs = {}
            if variant == "held":
                with spec.clock("hold"):
                    if slices is not None:
                        scan = scan.cropped(slice(slices.start, slices.stop), slice(None))
                        slices = None
                    scan = scan.held()
            elif variant == "zero":
                config = FBPConfig if method == "fbp" else FourierConfig
                kwargs["config"] = config(exterior="zero")
            else:
                raise ValueError(f"unknown diagnostic variant: {variant}")
            with spec.clock("reconstruct"):
                result = tj.reconstruct(scan, method, slices=slices, out=output, **kwargs)
            with spec.clock("flush"):
                output.flush()
                with Path(spec.out).open("r+b") as file:
                    os.fsync(file.fileno())
                    spec.result["durable_at"] = time.time()
        if spec.holds_check_row:
            spec.save_check_slice(result.volume[spec.check_row - spec.region_r0])
    spec.finish()


if __name__ == "__main__":
    main()
