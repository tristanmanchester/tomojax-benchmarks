"""Where Vo's search starts to lock onto its window edge (a diagnostic on clean renders, not the set).

    vo_range.py algotom|tomopy N_PER_MODEL
    vo_range.py algotom|tomopy centred   # every clean render, window of default width centred on the truth

Takes clean renders (vo_check.py render) whose object lies inside the field and whose axis is
within 0.1 n of the middle, and runs find_center_vo with search half-widths from the default up
to the held-out set's 0.46 n. For Algotom it also saves the coarse metric over every column.
Offset convention as in heldout_run.py: axis column = (n - 1) / 2 - center_px.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

C = Path(os.environ["C"])
H, CK, OUT = C / "heldout", C / "heldout-clean", C / "results" / "heldout-clean"
HALF = (None, 0.1, 0.2, 0.3, 0.46)  # None: the library's default window


def pick(k):
    plan = {s["id"]: s for s in json.loads((H / "plan.json").read_text())}
    have = {f.stem for f in (CK / "scans").glob("*.npz")}
    out = []
    for model in sorted({s["model"] for s in plan.values()}):
        ok = [s for i, s in sorted(plan.items()) if i in have and s["model"] == model and not s["truncated"]
              and abs(s["center_px"]) <= 0.1 * s["n"] and s["n"] <= 1024]
        out += ok[:k]
    return out


def sinogram(s):
    z = np.load(CK / "scans" / f"{s['id']}.npz")
    proj, ang = z["projections"], z["angles_deg"]
    keep = np.abs(ang - ang[0]) <= 180.0 + 1e-6
    return np.ascontiguousarray(proj[keep]), proj.shape[1] // 2


def centred(lib):
    """Default-width window moved to sit on the true axis: tests the offset convention at any offset."""
    plan = {s["id"]: s for s in json.loads((H / "plan.json").read_text())}
    rows = []
    for f in sorted((CK / "scans").glob("*.npz")):
        s = plan[f.stem]
        tomo, mid = sinogram(s)
        n = tomo.shape[2]
        col = (n - 1) / 2 - s["center_px"]
        if lib == "algotom":
            from algotom.prep.calculation import find_center_vo

            est = find_center_vo(tomo[:, mid, :], start=col - n / 16, stop=col + n / 16, ncore=4)
        else:
            import tomopy

            est = tomopy.find_center_vo(tomo, ind=mid, smin=-50 - s["center_px"], smax=50 - s["center_px"], ncore=4)
        rows.append({"id": s["id"], "n": n, "truth": s["center_px"], "truncated": s["truncated"], "estimate": (n - 1) / 2 - float(est)})
        print(rows[-1], flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"centred-{lib}.json").write_text(json.dumps(rows))


def main():
    lib = sys.argv[1]
    if sys.argv[2] == "centred":
        return centred(lib)
    k = int(sys.argv[2])
    rows = []
    for s in pick(k):
        tomo, mid = sinogram(s)
        sino, n = tomo[:, mid, :], tomo.shape[2]
        row = {"id": s["id"], "model": s["model"], "n": n, "truth": s["center_px"], "est": {}}
        for h in HALF:
            if lib == "algotom":
                from algotom.prep.calculation import find_center_vo

                kw = {} if h is None else {"start": (n - 1) / 2 - h * n, "stop": (n - 1) / 2 + h * n}
                col = find_center_vo(sino, ncore=4, **kw)
            else:
                import tomopy

                kw = {} if h is None else {"smin": -h * n, "smax": h * n}
                col = tomopy.find_center_vo(tomo, ind=mid, ncore=4, **kw)
            row["est"]["default" if h is None else f"{h}"] = (n - 1) / 2 - float(col)
        if lib == "algotom" and n <= 1000:  # the coarse metric itself, no downsampling at this width
            import scipy.ndimage as ndi
            from algotom.prep.calculation import calculate_center_metric, make_inverse_double_wedge_mask

            sd = ndi.gaussian_filter(sino, (3, 1), mode="reflect")
            mask = make_inverse_double_wedge_mask(2 * sd.shape[0], n, 0.5 * 0.5 * n)
            cols = np.arange(int((n - 1) / 2 - 0.46 * n), int((n - 1) / 2 + 0.46 * n) + 1)
            row["metric"] = {"offset_px": [(n - 1) / 2 - c for c in cols],
                             "value": [float(calculate_center_metric(c, sd, np.fliplr(sd), np.flipud(sd), mask)) for c in cols]}
        rows.append(row)
        print(row["id"], row["model"], n, f"truth {s['center_px']:+.2f}", {a: round(b, 2) for a, b in row["est"].items()}, flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"range-{lib}.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    main()
