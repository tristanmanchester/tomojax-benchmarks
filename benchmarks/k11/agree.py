"""Check every case's slice of detector row 1080 against the others; runs where the slices are.

    python agree.py [REFERENCE_CASE_PREFIX]

For each finished case, its first repeat's slice is compared, inside the sample
(a disc of radius 0.33 of the width), with TomoJAX's FBP and with one slice per
library and method, after the one of the eight flips and transposes that matches best
(libraries differ in image orientation). A mirror (a flip or transpose with no
matching turn) is reported separately from a rotation, since only a mirror changes
handedness. Writes results/agreement.json and results/slices.png (centre crops,
each oriented to the reference).
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np

from cases import H

TRANSFORMS = {
    "id": (lambda a: a, False),
    "rot180": (lambda a: a[::-1, ::-1], False),
    "rot90": (lambda a: a.T[::-1], False),
    "rot270": (lambda a: a.T[:, ::-1], False),
    "flipud": (lambda a: a[::-1], True),
    "fliplr": (lambda a: a[:, ::-1], True),
    "T": (lambda a: a.T, True),
    "T rot180": (lambda a: a.T[::-1, ::-1], True),
}


def box5(a):
    """5 x 5 moving mean: takes pixel noise out of the comparison, keeps the structure."""
    c = np.cumsum(np.cumsum(np.pad(a, 3, mode="edge"), 0, dtype=np.float64), 1)
    return (c[5:, 5:] - c[:-5, 5:] - c[5:, :-5] + c[:-5, :-5])[:-1, :-1] / 25


def best_match(img, ref, disc):
    scores = {k: float(np.corrcoef(tf(img)[disc], ref[disc])[0, 1]) for k, (tf, _) in TRANSFORMS.items()}
    k = max(scores, key=scores.get)
    return k, scores[k]


def patch_response(image, reference):
    """Fit a translation on four patches and test it on four disjoint patches."""
    from scipy.optimize import minimize

    side = 256
    half = side // 2
    centre = len(image) // 2
    radius = len(image) // 6
    win = np.outer(np.hanning(side), np.hanning(side))
    fy, fx = np.meshgrid(np.fft.fftfreq(side), np.fft.fftfreq(side), indexing="ij")
    patches = [(0, -1), (1, 0), (0, 1), (-1, 0), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    cross, power_a, power_b = [], np.zeros_like(win), np.zeros_like(win)
    for iy, ix in patches:
        y, x = centre + iy * radius, centre + ix * radius
        crop = np.s_[y-half:y+half, x-half:x+half]
        a, b = image[crop], reference[crop]
        A, B = np.fft.fft2((a - a.mean()) * win), np.fft.fft2((b - b.mean()) * win)
        aa, bb = abs(A)**2, abs(B)**2
        cross.append(A * B.conj() / np.sqrt(aa.sum() * bb.sum()))
        if len(cross) > 4:
            power_a += aa
            power_b += bb

    def score(cross_spectrum, shift):
        phase = -2j * np.pi * (fy * shift[0] + fx * shift[1])
        return float((cross_spectrum * np.exp(phase)).sum().real)

    train, test = np.mean(cross[:4], axis=0), np.mean(cross[4:], axis=0)
    fit = minimize(lambda shift: -score(train, shift), [0., 0.], bounds=[(-1.5, 1.5)] * 2)
    freq = np.hypot(fy, fx)
    low, high = (freq >= 0.02) & (freq < 0.10), (freq >= 0.30) & (freq < 0.48)
    gain = np.sqrt((power_a[high].sum() / power_b[high].sum()) / (power_a[low].sum() / power_b[low].sum()))
    return {"shift_yx": fit.x.round(3).tolist(), "held_out_native": round(score(test, [0., 0.]), 5),
            "held_out_shifted": round(score(test, fit.x), 5), "high_vs_low_amplitude": round(float(gain), 4)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", nargs="?", default="tomojax-fbp-pipeline")
    parser.add_argument("--root", type=Path, default=Path(H))
    args = parser.parse_args()
    root = args.root
    ok = {}
    for path in sorted(glob.glob(f"{root}/results/*/rep*.json")):
        if path.endswith(".failed.json"):
            continue
        r = json.load(open(path))
        if r["case"]["scan"] != "k11-52544":
            continue  # the synthetic twin is scored against its truth by quality.py
        cid = r["case"]["id"]
        if cid not in ok or r["rep"] < ok[cid]["rep"]:
            ok[cid] = r
    slices = {}
    for cid, result in ok.items():
        if result.get("check_slice"):
            relative = Path(result["check_slice"]).relative_to(H)
            path = root / relative
            if not path.is_file():
                raise FileNotFoundError(path)
            slices[cid] = np.load(path, mmap_mode="r")
    prefix = args.reference
    candidates = [cid for cid in sorted(slices) if prefix in cid and not ok[cid]["case"]["params"]]
    ref_id = min(candidates, key=lambda cid: "-band256-" not in cid)
    ref = slices[ref_id]
    n = ref.shape[0]
    yy, xx = np.mgrid[:n, :n]
    disc = (yy - n / 2) ** 2 + (xx - n / 2) ** 2 < (0.33 * n) ** 2

    out = {"reference": ref_id, "cases": {}, "pairs": {}, "pair_details": {}}
    smooth_ref = box5(ref)[disc]
    shifted_representatives = {}
    for cid, img in sorted(slices.items()):
        if img.shape != ref.shape:
            out["cases"][cid] = {"error": f"shape {img.shape}, reference {ref.shape}"}
            continue
        k, corr = best_match(img, ref, disc)
        oriented = TRANSFORMS[k][0](img)
        slope = float(np.polyfit(ref[disc], oriented[disc], 1)[0])
        smooth = float(np.corrcoef(box5(oriented)[disc], smooth_ref)[0, 1])
        out["cases"][cid] = {"job": ok[cid]["slurm_job"], "rep": ok[cid]["rep"], "corr": round(corr, 5), "corr_5x5": round(smooth, 5), "orientation": k,
                             "mirror": TRANSFORMS[k][1], "scale_vs_reference": round(slope, 4)}

        case = ok[cid]["case"]
        grid_shift = None
        if case["library"] in {"tomopy", "tomocupy"}:
            grid_shift = (0.5, -0.5)
        if (case["library"], case["method"]) == ("httomo", "lprec"):
            # Measured on the earlier Shepp-filter run. Test on the ramp runs.
            grid_shift = (-0.5, -0.5)
        if grid_shift is not None:
            # TomoPy and tomocupy offsets came from the independent Gaussian phantom.
            # Retain the native-grid score and test that fixed offset on the scan.
            from scipy.fft import fft2, ifft2
            from scipy.ndimage import fourier_shift

            shifted = ifft2(fourier_shift(fft2(img), grid_shift)).real
            if not ok[cid]["case"]["params"]:
                name = (ok[cid]["case"]["library"], ok[cid]["case"]["method"])
                shifted_representatives.setdefault(name, shifted)
            out["cases"][cid]["grid_shift_yx"] = list(grid_shift)
            out["cases"][cid]["corr_shifted_grid"] = round(
                float(np.corrcoef(TRANSFORMS[k][0](shifted)[disc], ref[disc])[0, 1]), 5
            )

    # Tuning a chunk should change throughput, not the output grid or image.
    out["chunk_agreement"] = {}
    for cid, img in slices.items():
        params = dict(ok[cid]["case"]["params"])
        if "nsino" not in params:
            continue
        baseline = cid.replace(f"-nsino{params['nsino']}-", "-")
        if baseline in slices:
            a = np.asarray(img, dtype=np.float64)
            b = np.asarray(slices[baseline], dtype=np.float64)
            out["chunk_agreement"][cid] = {"reference": baseline, "relative_l2": float(np.linalg.norm(a-b) / np.linalg.norm(b))}

    # One slice per library and method, compared with each other.
    reps = {}
    for cid in sorted(slices):
        r = ok[cid]["case"]
        if r["params"]:  # convention probes are not a library's result
            continue
        reps.setdefault(f"{r['library']}-{r['method']}", cid)
    names = sorted(reps)
    out["patch_response"] = {
        name: patch_response(TRANSFORMS[out["cases"][cid]["orientation"]][0](slices[cid]), ref)
        for name, cid in reps.items()
    }
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            A, B = slices[reps[a]], slices[reps[b]]
            if A.shape == B.shape:
                transform, score = best_match(A, B, disc)
                aligned = TRANSFORMS[transform][0](A)
                smooth = np.corrcoef(box5(aligned)[disc], box5(B)[disc])[0, 1]
                pair = f"{a} | {b}"
                ca, cb = ok[reps[a]]["case"], ok[reps[b]]["case"]
                moved_a = shifted_representatives.get((ca["library"], ca["method"]), A)
                moved_b = shifted_representatives.get((cb["library"], cb["method"]), B)
                grid_a = TRANSFORMS[transform][0](moved_a)
                grid_score = float(np.corrcoef(grid_a[disc], moved_b[disc])[0, 1])
                grid_smooth = np.corrcoef(box5(grid_a)[disc], box5(moved_b)[disc])[0, 1]
                out["pairs"][pair] = round(score, 5)
                out["pair_details"][pair] = {"a": reps[a], "b": reps[b], "orientation": transform,
                                             "corr_5x5": round(float(smooth), 5), "corr_shifted_grid": round(grid_score, 5),
                                             "corr_shifted_5x5": round(float(grid_smooth), 5)}
    with open(f"{root}/results/agreement.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out["cases"], indent=1))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    c, h = n // 2, 300
    fig, axes = plt.subplots(int(np.ceil(len(names) / 4)), 4, figsize=(14, 4.0 * np.ceil(len(names) / 4)))
    for ax in axes.flat:
        ax.axis("off")
    for ax, name in zip(axes.flat, names):
        img = slices[reps[name]]
        info = out["cases"][reps[name]]
        crop = TRANSFORMS[info.get("orientation", "id")][0](img)[c - h : c + h, c - h : c + h]
        lo, hi = np.percentile(crop, [1, 99])
        ax.imshow(crop, cmap="gray", vmin=lo, vmax=hi)
        ax.set_title(f"{name}\ncorr {info.get('corr', float('nan')):.4f}, {info.get('orientation')}", fontsize=10)
    fig.suptitle("Detector row 1080 · central 600 × 600 pixels · oriented to TomoJAX FBP", y=0.986, fontsize=13)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.92, bottom=0.02, hspace=0.28, wspace=0.08)
    fig.savefig(f"{root}/results/slices.png", dpi=84)


if __name__ == "__main__":
    main()
