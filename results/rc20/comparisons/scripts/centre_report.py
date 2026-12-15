"""Centre-finding tables from the pulled JSON (runs on the laptop).

    python centre_report.py RESULTS_DIR REFERENCE_CSV
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

R = Path(sys.argv[1]) / "centre"
REF = {row["scan"]: float(row["opposite"]) for row in csv.DictReader(open(sys.argv[2]))}


def stats(err):
    a = np.abs(np.asarray(err, float))
    return f"{np.median(a):.2f} | {np.percentile(a, 90):.1f} | {a.max():.1f} | {(a <= 1).sum()} | {(a <= 5).sum()}"


def stress(variant=""):
    sfx = f"-{variant}" if variant else ""
    tj = json.loads((R / f"stress-tomojax{sfx}.json").read_text()) if (R / f"stress-tomojax{sfx}.json").exists() else None
    print(f"\n#### Stress suite{(' (' + variant + ')') if variant else ' (combined defects)'}\n")
    print("| Method | Median abs. error (px) | 90th pct. | Worst | Within 1 px | Within 5 px | Median time (s) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    truth, notes = None, []
    if tj:
        truth = np.array([r["truth"] for r in tj])
        print(f"| TomoJAX `tj.align(fit=\"center\")` | {stats([r['error'] for r in tj])} | {np.median([r['seconds'] for r in tj]):.2f} |")
    for lib, label in (("algotom", "Algotom 1.7 `find_center_vo`"), ("tomopy", "TomoPy 1.15 `find_center_vo`")):
        p = R / f"stress-{lib}{sfx}.json"
        if not p.exists():
            continue
        d = json.loads(p.read_text())
        truth = np.array([r["truth"] for r in d])
        for mode in ("default", "wide"):
            print(f"| {label}, {mode} search | {stats([r[mode]['error'] for r in d])} | "
                  f"{np.median([r[mode]['seconds'] for r in d]):.2f} |")
        half = 32 if lib == "algotom" else 50
        inside = np.abs(truth) <= half
        e = np.abs(np.array([r["default"]["error"] for r in d])[inside])
        line = (f"{label}: {inside.sum()} of {len(d)} truths lie inside its default ±{half} px search; there the median error "
                f"is {np.median(e):.1f} px and {(e <= 1).sum()} are within 1 px.")
        if tj:
            t = np.abs(np.array([r["error"] for r in tj])[inside])
            line += f" TomoJAX on the same scans: median {np.median(t):.2f} px, worst {t.max():.2f} px."
        notes.append(line)
    print("\n" + "\n".join(notes))


def diad():
    files = sorted(R.glob("diad-k11-*.json"))
    tp = {}
    for f in R.glob("diad-tomopy-*.json"):
        d = json.loads(f.read_text())
        tp[d["scan"]] = d
    if not files:
        return
    print("\n#### 22 DIAD bands\n")
    cols = {"tomojax": "TomoJAX", "algotom_default": "Algotom Vo, default", "algotom_wide": "Algotom Vo, wide",
            "tomopy_default": "TomoPy Vo, default", "tomopy_wide": "TomoPy Vo, wide"}
    errs = {k: {"ref": [], "crop": []} for k in cols}
    secs = {k: [] for k in cols}
    for f in files:
        d = json.loads(f.read_text())
        name = d["scan"]
        if name in tp:
            for crop in ("full", "left240", "right240"):
                d[crop].update(tp[name].get(crop, {}))
        for k in cols:
            if k not in d["full"]:
                continue
            full = d["full"][k]
            if name in REF:
                errs[k]["ref"].append(full - REF[name])
            for crop, shift in (("left240", 120.0), ("right240", -120.0)):
                errs[k]["crop"].append(d[crop][k] - full - shift)
            secs[k] += [d[c][k + "_seconds"] for c in ("full", "left240", "right240") if k + "_seconds" in d[c]]
    print("| Method | vs opposite-views, median (px) | worst (px) | ±120 px crop consistency, median (px) | worst (px) | Median time (s) |")
    print("|---|---:|---:|---:|---:|---:|")
    for k, label in cols.items():
        if not errs[k]["crop"]:
            continue
        a, b = np.abs(errs[k]["ref"]), np.abs(errs[k]["crop"])
        t = f"{np.median(secs[k]):.2f}" if secs[k] else "—"
        print(f"| {label} | {np.median(a):.2f} | {a.max():.2f} | {np.median(b):.2f} | {b.max():.2f} | {t} |")
    print(f"\n{len(files)} bands scored.")


if __name__ == "__main__":
    stress()
    stress("clean")
    diad()


def stress_figure(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(10, 8.6), sharex=True, sharey=True)
    ranges = {"default": "Vo's default search (Algotom ±32 px, TomoPy ±50 px)", "wide": "Vo searching ±152 px, covering every true axis"}
    for row, mode in enumerate(("default", "wide")):
        for col, variant in enumerate(("", "clean")):
            ax = axes[row, col]
            sfx = f"-{variant}" if variant else ""
            series = [("tomojax", None, "TomoJAX", "#1f5fbf", "o"), ("algotom", mode, "Algotom Vo", "#d0632a", "s"),
                      ("tomopy", mode, "TomoPy Vo", "#3b9a4a", "^")]
            for lib, m, label, color, mark in series:
                p = R / f"stress-{lib}{sfx}.json"
                if not p.exists():
                    continue
                d = json.loads(p.read_text())
                t = [r["truth"] for r in d]
                e = [r["estimate"] if m is None else r[m]["estimate"] for r in d]
                ax.plot(t, e, mark, color=color, ms=4, alpha=0.8, label=label, mfc=color if lib == "tomojax" else "none")
            ax.plot([-155, 155], [-155, 155], "k-", lw=0.6)
            if mode == "default":
                ax.axvspan(-32, 32, color="0.9", zorder=0)
            ax.set_ylim(-320, 320)
            ax.grid(alpha=0.3)
            ax.set_title(("With rings, streaks and a spoiled flat" if not variant else "Same scans without defects") + "\n" + ranges[mode], fontsize=9)
            if row == 1:
                ax.set_xlabel("true axis offset (px)")
            if col == 0:
                ax.set_ylabel("estimated axis offset (px)")
    axes[0, 0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


if len(sys.argv) > 3:
    stress_figure(sys.argv[3])
