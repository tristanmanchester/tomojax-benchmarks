"""Score each library's slice of the synthetic twin (``sim_scan.py``) against its truth.

    python quality.py [--root HARNESS_ROOT] [--sim SIM_ROOT]

For each finished ``k11-sim`` case (first repeat), the check slice is put in the
truth's orientation (the best of the eight flips and transposes), registered to the
truth by a sub-pixel translation (libraries centre their grids differently) and scaled
by least squares (libraries use different units). Reported, inside the 1,000-pixel
cylinder plus a 50-pixel margin:

- ``rel_l2``: relative L2 error against the truth;
- ``noise``: standard deviation over mean in the cylinder's flat interior (10 pixels
  from every edge), the noise each method passes;
- ``edge_10_90_px``: 10-90% rise of the cylinder's outer edge, from the radial profile;
- ``small_disk_contrast``: mean over the 3-pixel disks of (disk - surround) / truth's.

Writes results/quality.json.
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
from scipy import ndimage, optimize
from scipy.fft import fft2, ifft2

from cases import H

TRANSFORMS = {
    "id": lambda a: a,
    "rot180": lambda a: a[::-1, ::-1],
    "rot90": lambda a: a.T[::-1],
    "rot270": lambda a: a.T[:, ::-1],
    "flipud": lambda a: a[::-1],
    "fliplr": lambda a: a[:, ::-1],
    "T": lambda a: a.T,
    "T rot180": lambda a: a.T[::-1, ::-1],
}


def shifted(img, shift):
    return ifft2(ndimage.fourier_shift(fft2(img), shift)).real


def register(img, truth, disc):
    """Integer peak of the cross-correlation, then a sub-pixel least-squares refinement."""
    xc = ifft2(fft2(img - img[disc].mean()) * np.conj(fft2(truth - truth[disc].mean()))).real
    peak = np.array(np.unravel_index(np.argmax(xc), xc.shape), float)
    peak[peak > np.array(xc.shape) / 2] -= np.array(xc.shape)[peak > np.array(xc.shape) / 2]
    start = -peak

    def cost(s):
        moved = shifted(img, s)[disc]
        a = moved @ truth[disc] / (truth[disc] @ truth[disc])
        return float(np.sum((moved / a - truth[disc]) ** 2))

    fit = optimize.minimize(cost, start, method="Nelder-Mead", options={"xatol": 0.01, "fatol": 1e-12})
    return fit.x


def edge_width(img, centre, radius=1000.0):
    n = img.shape[0]
    y, x = np.mgrid[:n, :n]
    r = np.hypot(x - centre, y - centre)
    band = (r > radius - 40) & (r < radius + 40)
    bins = np.round((r[band] - (radius - 40)) * 4).astype(int)
    prof = np.bincount(bins, img[band]) / np.maximum(np.bincount(bins), 1)
    radii = radius - 40 + np.arange(len(prof)) / 4
    inside, outside = prof[radii < radius - 15].mean(), prof[radii > radius + 15].mean()
    level = (prof - outside) / (inside - outside)
    # Last crossing of 0.9 and first crossing of 0.1 going outwards.
    r90 = radii[np.flatnonzero(level >= 0.9)[-1]]
    r10 = radii[np.flatnonzero(level <= 0.1)[0]]
    return float(r10 - r90)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path(H))
    p.add_argument("--sim", type=Path, required=True)
    a = p.parse_args()
    import sim_scan

    truth = np.load(a.sim / "truth.npy").astype(np.float64)
    n = truth.shape[0]
    c = (n - 1) / 2
    y, x = np.mgrid[:n, :n]
    r = np.hypot(x - c, y - c)
    disc = r <= 1050
    mu = sim_scan.MU
    flat = ndimage.binary_erosion(np.isclose(truth, mu) & (r < 990), iterations=10)
    small = [(dx, dy) for dx, dy, rad, k in sim_scan.DISKS if rad == 3.0]

    found = {}
    for path in sorted(glob.glob(f"{a.root}/results/*/rep*.json")):
        if path.endswith(".failed.json"):
            continue
        res = json.load(open(path))
        if res["case"]["scan"] != "k11-sim":
            continue
        cid = res["case"]["id"]
        if cid not in found or res["rep"] < found[cid]["rep"]:
            found[cid] = res
    out = {}
    for cid, res in sorted(found.items()):
        img = np.load(a.root / Path(res["check_slice"]).relative_to(H)).astype(np.float64)
        scores = {k: float(np.corrcoef(tf(img)[disc], truth[disc])[0, 1]) for k, tf in TRANSFORMS.items()}
        k = max(scores, key=scores.get)
        img = TRANSFORMS[k](img)
        shift = register(img, truth, disc)
        img = shifted(img, shift)
        scale = float(img[disc] @ truth[disc] / (truth[disc] @ truth[disc]))
        img = img / scale
        contrast = []
        for dx, dy in small:
            cx, cy = c + dx, c + dy
            rr = np.hypot(x - cx, y - cy)
            core, ring = rr <= 2, (rr > 6) & (rr <= 10)
            contrast.append((img[core].mean() - img[ring].mean()) / (truth[core].mean() - truth[ring].mean()))
        out[cid] = {
            "library": res["case"]["library"], "method": res["case"]["method"], "gpu_model": res["case"]["gpu_model"],
            "orientation": k, "shift_yx": [round(float(s), 3) for s in shift], "scale": scale,
            "rel_l2": float(np.linalg.norm((img - truth)[disc]) / np.linalg.norm(truth[disc])),
            "noise": float(img[flat].std() / img[flat].mean()),
            "edge_10_90_px": edge_width(img, c),
            "small_disk_contrast": float(np.mean(contrast)),
        }
        print(cid, {k: v for k, v in out[cid].items() if k not in ("library", "method", "gpu_model")}, flush=True)
    for name, case_truth in [("truth", truth)]:
        out[name] = {"edge_10_90_px": edge_width(case_truth, c), "noise": float(case_truth[flat].std() / case_truth[flat].mean())}
    with open(a.root / "results/quality.json", "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
