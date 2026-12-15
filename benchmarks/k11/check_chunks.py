"""Compare tuned and original row 1080 on the same scan, GPU setup, algorithm and grid.

Run on a compute node with both harness roots mounted. Match each tuned case to
its default-chunk result; the full primary matrix is separately compared to FBP.
"""

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("primary", type=Path)
    parser.add_argument("tuning", type=Path)
    args = parser.parse_args()
    baseline = {}
    for p in (args.primary / "results").glob("*/rep1.json"):
        rec = json.loads(p.read_text())
        if not rec["case"]["params"]:
            baseline[rec["case"]["id"]] = rec
    local = {p.parent.name: json.loads(p.read_bytes()) for p in (args.tuning / "results").glob("*/rep1.json")}
    rows = {}
    for p in sorted((args.tuning / "results").glob("*/rep1.json")):
        rec = json.loads(p.read_text())
        cid = rec["case"]["id"]
        params = dict(rec["case"]["params"])
        ref_id = cid.replace(f"-nsino{params.get('nsino')}-", "-")
        ref = baseline.get(ref_id) or (local.get(ref_id) if params else None)
        if ref is None and rec["case"]["library"] == "httomo":
            ref_id = cid.replace("-8xblackwell", "-1xblackwell")
            ref = baseline[ref_id]
        if ref is None and not params:
            # Additional window/method trials are registered to FBP by agree.py.
            continue
        a = np.load(rec["check_slice"]).astype(np.float64)
        b = np.load(ref["check_slice"]).astype(np.float64)
        if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
            raise ValueError(f"Invalid slices for {cid}, {ref_id}")
        rows[cid] = {"reference": ref_id, "relative_l2": float(np.linalg.norm(a-b) / np.linalg.norm(b)),
                     "max_abs": float(np.max(np.abs(a-b))), "job": rec["slurm_job"]}
    (args.tuning / "results/chunk-agreement.json").write_text(json.dumps(rows, indent=1, allow_nan=False))


if __name__ == "__main__":
    main()
