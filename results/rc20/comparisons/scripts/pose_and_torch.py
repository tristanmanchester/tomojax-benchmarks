"""Write the pose and PyTorch tables from the rc20 records, with pose/gradient errors."""

from pathlib import Path
from statistics import median
import json

C = Path(__file__).resolve().parents[1]
J = C / "json"


def read(path):
    return json.loads(path.read_text())


print("## Alignment\n")
print("Times start with the scan decoded. Each native-pitch fit ran in a fresh process on one V100S. The three-orbit walnut fit ran three times in one process.\n")
print("| Fit | Median time (s), range | Landmark RMS (px) | Worst view (px) | Image relative L2 |")
print("|---|---:|---:|---:|---:|")
for kind in ("parallel", "lamino", "cone", "sphere"):
    fits = [read(f) for f in sorted((C / "alignment").glob(f"align-{kind}-r*/fit.json"))]
    times = [d["wall_s"] for d in fits]
    q = fits[0].get("accuracy", {})
    cells = [f"{q[k]:.4g}" if k in q else "—" for k in ("landmark_rms_px", "worst_view_px", "image_relative_l2")]
    print(f"| {kind} | {median(times):.1f} ({min(times):.1f}–{max(times):.1f}) | " + " | ".join(cells) + " |")
    if kind == "sphere":
        cal = fits[0]["info"]["calibration"]
        tilt, center = cal["tilt"]["value"], cal["center"]["change"]
print(f"\nOn the K11 ruby sphere the fitted tilt was {tilt:.4f}° and the center correction was {center:.4f} native pixels. The independent track gave −35.3102° and +2.659 px.\n")
w = read(J / "align/walnut-rc20.json")
warm = median(r["seconds"] for r in w["rows"] if not r["cold"])
a, b = w["orbit_heights_mm"][1:]
x, y = w["authors_heights_mm"][1:]
print(f"On FIPS Walnut 1 the first fit took {w['rows'][0]['seconds']:.1f} s and the median of two warm fits was {warm:.1f} s. With orbit 1 fixed the recovered heights were {a:.3f} and {b:.3f} mm, against {x:.3f} and {y:.3f} mm in the authors’ corrected geometry.\n")

print("### Translation-only twin\n")
print("The 720-view, 256 × 256 twin has known per-view drift, slips and jitter. Times cover alignment in TomoJAX on one V100S or TomoPy on 20 CPU cores, within the same allocation. Both signs of the TomoPy shifts were scored and the lower landmark RMS is shown.\n")
print("| Method | Seconds | RMS (px) | Worst view (px) |\n|---|---:|---:|---:|")
align = J / "align-paired"
if not align.exists():
    align = J / "align"  # Partial report during collection.
t = read(align / "tomojax-720-256-256.json")
scores = read(align / "score-720-256-256.json")
print(f"| Declared poses | — | {scores['declared'][0]:.4f} | {scores['declared'][1]:.4f} |")
print(f"| TomoJAX | {median(r['seconds'] for r in t if not r['cold']):.1f} warm ({median(r['seconds'] for r in t if r['cold']):.1f} cold) | {t[0]['landmark_rms_px']:.4f} | {t[0]['worst_view_px']:.4f} |")
tp = align / "tomopy-720-256-256.json"
if tp.exists():
    for method in ("joint-default", "joint-demo", "seq-default"):
        times = [r["seconds"] for r in read(tp) if r["run"] == method]
        if times and method in scores:
            rms, worst = min((scores[method], scores[method + "-flipped"]), key=lambda pair: pair[0])
            print(f"| TomoPy {method} | {median(times):.1f} (n={len(times)}) | {rms:.4f} | {worst:.4f} |")
print("\n## PyTorch bridge\n")
print("TomoJAX rc20, JAX 0.12.1 and PyTorch 2.14.1+cu126 on one V100S. Grid-resident loss and gradient, median of three five-call means after warm-up.\n")
print("| Geometry | Volume | Views | Torch autograd (ms) | JAX autodiff (ms) | Explicit JAX pair (ms) | Relative gradient difference |")
print("|---|---|---:|---:|---:|---:|---:|")
for r in read(J / "torch/speed.json"):
    times = [1000 * r[k]["seconds_per_step"] for k in ("torch_autograd", "jax_value_and_grad", "jax_project_backproject")]
    print(f"| {r['geometry']} | {' × '.join(map(str, r['volume']))} | {r['views']} | " + " | ".join(f"{n:.1f}" for n in times) + f" | {r['grad_rel_diff_torch_vs_jax']:.2g} |")
print("\nOn the 48³ gradient check, the three columns of directional errors use the best central-difference step from 0.1 to 0.001 for each direction.\n")
print("| Geometry | Directional derivative relative errors | Adjoint mismatch |\n|---|---|---:|")
g = read(J / "torch/grad.json")
for kind in ("parallel", "lamino", "cone"):
    rows = [r for r in g if r["geometry"] == kind]
    ds = ", ".join(f"{r['best_rel']:.2g}" for r in rows if "best_rel" in r)
    adj = next(r["adjoint_mismatch"] for r in rows if "adjoint_mismatch" in r)
    print(f"| {kind} | {ds} | {adj:.2g} |")
