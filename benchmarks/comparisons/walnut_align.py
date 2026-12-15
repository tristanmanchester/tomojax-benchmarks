"""Walnut 1 alignment row on rc20: default tj.align(fit="translations") on the three orbits.

    walnut_align.py OUT.json

The scan is all 3,600 native views from the scanner's original geometry record (as in the
measurements-page row). One process: the first call is cold, the next two are warm. Orbit
heights are expressed with orbit 1 fixed and compared with the authors' corrected geometry.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np

C = Path(os.environ["C"])
W = Path(os.environ["W"])
logging.getLogger("tifffile").setLevel(logging.ERROR)

from walnut import load_scan  # noqa: E402
from walnut_alignment import _orbit_one_fixed, object_motion  # noqa: E402

import tomojax as tj  # noqa: E402

path = W / "data/walnut/Walnut1"
t = time.perf_counter()
original = load_scan(path, [1, 2, 3], 1, binning=1, original=True).held()
corrected = load_scan(path, [1, 2, 3], 1, binning=1)
load_s = time.perf_counter() - t
rows = []
for rep in range(3):
    t = time.perf_counter()
    result = tj.align(original, fit=("translations",))
    import jax

    jax.block_until_ready(result.image)
    rows.append({"rep": rep, "cold": rep == 0, "seconds": time.perf_counter() - t})
    print(rows[-1], flush=True)
aligned = _orbit_one_fixed(result.scan, original)
per = len(original.angles) // 3
heights = object_motion(aligned, original)[:, 2, 3].reshape(3, per).mean(axis=1)
authors = object_motion(corrected, original)[:, 2, 3].reshape(3, per).mean(axis=1)
out = {"tomojax": tj.__version__, "views": len(original.angles), "shape": list(original.projections.shape),
       "load_seconds": load_s, "rows": rows, "orbit_heights_mm": heights.tolist(),
       "authors_heights_mm": authors.tolist(), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
print(json.dumps(out), flush=True)
