"""Centre of I13 159815 from the full height (rows 300-1860, binned 8x in rows), and per height band.

    i13_centre_full.py DIR OUT.json     # DIR from i13_full.py (GPU, tj env)

1. tj.align(fit="center") on the whole height, as a user would run it.
2. tj.align(fit="center") on each of 13 bands of 15 binned rows (120 detector rows each).
3. Algotom find_center_vo (defaults) on the middle row of each band, first 180 degrees.
4. The opposed-pair offset (theta, theta + 180), median over every 5th pair, for every binned row.
Offsets are px from the detector middle, positive = axis left of the middle (Savu: +120.0).
"""
import json, sys, time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
import tomojax as tj

d, out = Path(sys.argv[1]), Path(sys.argv[2])
proj = np.concatenate([np.load(f) for f in sorted(d.glob("proj-*.npy"))])
ang = np.load(d / "angles.npy")
V, NR, n = proj.shape
ROW0, B = 300, 8
res = {"rows_binned": B, "row0": ROW0}


def centre(p):
    r = p.shape[1]
    geo = tj.ParallelGeometry(tj.Grid(n, n, r, 1.0, 1.0, 1.0), tj.Detector(n, r, 1.0, 1.0), ang)
    t = time.perf_counter()
    fit = tj.align(tj.Scan(np.ascontiguousarray(p, np.float32), geo), fit="center")
    return float(fit.info["calibration"]["center"]["change"]), time.perf_counter() - t


full = proj.astype(np.float32)
del proj
c, t = centre(full)
c2, t2 = centre(full)
res["full_height"] = {"estimate": c, "seconds_first": t, "seconds_second": t2, "estimate_second": c2}
print("full height", res["full_height"], flush=True)

from algotom.prep.calculation import find_center_vo

half = np.abs(ang - ang[0]) <= 180 + 1e-6
res["bands"] = []
for b0 in range(0, NR - 14, 15):
    p = full[:, b0 : b0 + 15]
    c, t = centre(p)
    vo = (n - 1) / 2 - float(find_center_vo(np.ascontiguousarray(p[half, 7], np.float32)))
    row = {"detector_rows": [ROW0 + B * b0, ROW0 + B * (b0 + 15)], "tomojax": c, "tomojax_seconds": t, "algotom_vo": vo}
    res["bands"].append(row)
    print(row, flush=True)


def shift(f, g):
    f = gaussian_filter1d(np.gradient(f), 1.5); g = gaussian_filter1d(np.gradient(g), 1.5)
    f -= f.mean(); g -= g.mean()
    m = 4 * n
    xc = np.fft.irfft(np.fft.rfft(g, m) * np.conj(np.fft.rfft(f, m)), m)
    k = int(np.argmax(xc)); y0, y1, y2 = xc[k - 1], xc[k], xc[(k + 1) % m]
    s = k + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return s - m if s > m / 2 else s


hv = int(np.argmin(np.abs(ang - (ang[0] + 180))))
res["pairs"] = []
for r in range(NR):
    c = np.array([shift(full[k, r], full[k + hv, r][::-1]) / 2 for k in range(0, V - hv, 5)])
    res["pairs"].append({"detector_row": ROW0 + B * r + B / 2, "median": float(np.median(c)),
                         "p5": float(np.percentile(c, 5)), "p95": float(np.percentile(c, 95))})
out.write_text(json.dumps(res, indent=1))
print("done", flush=True)
