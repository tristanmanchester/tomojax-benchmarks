"""Measure image error inside the conventional panel field, in the extension, and at the join."""

import argparse
import json
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("slices", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
truth, wide, offset = [
    np.load(args.slices / (name + ".npy"), mmap_mode="r")
    for name in ("truth", "double", "half")
]
n = truth.shape[0]
coords = np.arange(n) - (n - 1) / 2
regions = {
    "field": (0, 2496),
    "inner": (0, 1280),
    "extension": (1280, 2496),
    "join": (0, 64),
    "rim": (0.45 * n, 2496),
    "outer_air": (0.485 * n, 2496),
}
records = {}
for name, (image, reference) in {
    "half_truth": (offset, truth),
    "wide_truth": (wide, truth),
    "half_wide": (offset, wide),
}.items():
    totals = {k: np.zeros(3) for k in regions}
    for i in range(0, n, 64):
        r = np.hypot(coords, coords[i : i + 64, None])
        ref = reference[i : i + 64].astype(np.float64)
        error = image[i : i + 64].astype(np.float64) - ref
        for region, (lo, hi) in regions.items():
            mask = (r >= lo) & (r < hi)
            totals[region] += np.array(
                [(error[mask] ** 2).sum(), (ref[mask] ** 2).sum(), mask.sum()]
            )
    records[name] = {
        k: {
            "relative_rms": float(np.sqrt(err / norm)) if norm else None,
            "rms": float(np.sqrt(err / count)),
            "pixels": int(count),
        }
        for k, (err, norm, count) in totals.items()
    }
args.output.write_text(json.dumps(records, indent=2) + "\n")
