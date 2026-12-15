"""Tables and figure for the held-out centre set (runs on the laptop).

    heldout_report.py RESULTS_DIR MANIFEST FIG.png
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

R = Path(sys.argv[1]) / "heldout-paired"
M = json.loads(Path(sys.argv[2]).read_text())
SCANS = {s["id"]: s for s in M["scans"]}
METHODS = [("tomojax", "default", "TomoJAX, default (direct fit)"), ("tomojax", "joint", "TomoJAX, `method=\"joint\"`"),
           ("algotom", "default", "Algotom Vo, default search"), ("algotom", "wide", "Algotom Vo, ±0.46 n search"),
           ("tomopy", "default", "TomoPy Vo, default search"), ("tomopy", "wide", "TomoPy Vo, ±0.46 n search"),
           ("algotom", "moderate", "Algotom Vo, ±0.30 n search"), ("tomopy", "moderate", "TomoPy Vo, ±0.30 n search")]
METHODS += [(lib, mode + "_all_cpus", label + ", ten cores") for lib, mode, label in METHODS if lib != "tomojax"]



def load(lib):
    """Rows of a library from its run and any resumed shards (heldout_run.py SHARD=k/K)."""
    rows = {}
    for p in sorted(R.glob(f"{lib}.json")) + sorted(R.glob(f"{lib}-s*.json")):
        rows.update({r["id"]: r for r in json.loads(p.read_text())})
    return list(rows.values())


def inside(lib, s):
    """Whether a scan's true axis lies inside the library's default Vo search window."""
    n, col = s["n"], (s["n"] - 1) / 2 - s["center_px"]
    if lib == "algotom":  # columns n//2 -+ n//16
        return n // 2 - n // 16 <= col <= n // 2 + n // 16
    if lib == "tomopy":  # columns n//2 -+ 50
        return n // 2 - 50 <= col <= n // 2 + 50
    return True


def stats(err):
    a = np.abs(np.asarray(err, float))
    bad = ~np.isfinite(a)
    a = np.where(bad, np.inf, a)
    return (f"{np.median(a):.2f} | {np.percentile(a, 90):.1f} | {np.max(a):.1f} | {(a <= 1).sum()} | {(a <= 5).sum()}"
            + (f" | {bad.sum()}" if True else ""))


def synthetic():
    print(f"\n#### Held-out synthetic scans ({len(SCANS)}; truth known)\n")
    print("| Method | Median abs. error (px) | 90th pct. | Worst | Within 1 px | Within 5 px | Failed | Median time (s) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    by = defaultdict(dict)
    for lib, mode, label in METHODS:
        rows = [r for r in load(lib) if r["set"] == "synthetic"]
        if not rows:
            continue
        err = [r[mode]["error"] if r[mode]["error"] is not None else np.nan for r in rows]
        t = np.median([r[mode]["seconds"] for r in rows])
        print(f"| {label} | {stats(err)} | {t:.2f} |")
        for r in rows:
            by[(lib, mode)][r["id"]] = r[mode]["error"]
    print("\nDefault Vo searches scored only on the scans whose true axis lies inside the search window"
          " (Algotom: columns n/2 ± n/16; TomoPy: n/2 ± 50 px):\n")
    print("| Method | Scans inside | Median abs. error (px) | 90th pct. | Worst | Within 1 px | Within 5 px | Failed | TomoJAX on the same scans (median, worst) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    tjrows = {r["id"]: r for r in load("tomojax") if r["set"] == "synthetic"}
    for lib, mode, label in METHODS:
        if lib == "tomojax" or mode != "default":
            continue
        rows = [r for r in load(lib) if r["set"] == "synthetic" and inside(lib, SCANS[r["id"]])]
        if not rows:
            continue
        err = [r[mode]["error"] for r in rows]
        tj_err = np.abs([tjrows[r["id"]]["default"]["error"] for r in rows if r["id"] in tjrows and tjrows[r["id"]]["default"]["error"] is not None])
        print(f"| {label} | {len(rows)} | {stats(err)} | {np.median(tj_err):.2f}, {np.max(tj_err):.2f} |")
    for lib in ("algotom", "tomopy"):
        outside = sorted(abs(s["center_px"]) / s["n"] for s in SCANS.values() if not inside(lib, s))
        print(f"\n{lib}: {len(SCANS) - len(outside)} of {len(SCANS)} true axes inside the default window; "
              f"the other {len(outside)} lie {min(outside):.3f}–{max(outside):.3f} of the detector width from the middle.")
    # Breakdown by forward model and by truncation, median abs error.
    groups = {f"model: {m}": [i for i, s in SCANS.items() if s["model"] == m] for m in sorted({s["model"] for s in SCANS.values()})}
    groups["object inside the field"] = [i for i, s in SCANS.items() if not s["truncated"]]
    groups["object wider than the field"] = [i for i, s in SCANS.items() if s["truncated"]]
    groups["Axis-offset magnitude ≤ n/16"] = [i for i, s in SCANS.items() if abs(s["center_px"]) <= s["n"] / 16]
    groups["Axis-offset magnitude > n/16"] = [i for i, s in SCANS.items() if abs(s["center_px"]) > s["n"] / 16]
    cols = [(k, lbl) for k, lbl in (((lib, mode), label) for lib, mode, label in METHODS) if by.get(k) and not k[1].endswith("_all_cpus")]
    print("\nMedian absolute error (px) by subset; in brackets, scans within 1 px.\n")
    print("| Subset | Scans | " + " | ".join(lbl for _, lbl in cols) + " |")
    print("|---|---:|" + "---:|" * len(cols))
    for g, ids in groups.items():
        cells = []
        for k, _ in cols:
            e = np.abs(np.array([by[k].get(i, np.nan) if by[k].get(i) is not None else np.nan for i in ids], float))
            e = np.where(np.isfinite(e), e, np.inf)
            cells.append(f"{np.median(e):.2f} ({(e <= 1).sum()})" if len(e) else "—")
        print(f"| {g} | {len(ids)} | " + " | ".join(cells) + " |")
    com = [s["com_center_px"] - s["center_px"] for s in SCANS.values() if s["com_center_px"] is not None]
    print(f"\nTruth check: on the {len(com)} untruncated scans the clean data's centre-of-mass sinusoid puts the axis "
          f"within {np.max(np.abs(com)):.3f} px of the planted value (median {np.median(np.abs(com)):.4f} px).")


def real():
    entries = {e["id"]: e for e in M.get("real", [])}
    if not entries:
        return
    print("\n#### Real scans: axis shift under seeded crops (truth: (left − right) / 2 crop widths)\n")
    print("| Method | Crops | Median abs. error (px) | 90th pct. | Worst | Within 1 px | Within 5 px | Failed | Median time (s) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    ref_rows = []
    for lib, mode, label in METHODS:
        rows = [r for r in load(lib) if r["set"] == "real"]
        if not rows:
            continue
        full = {r["scan"]: r[mode]["estimate"] for r in rows if r["shift"] == 0 and r["id"].endswith(":0:0")}
        err = [(r[mode]["estimate"] - full[r["scan"]] - r["shift"] if None not in (r[mode]["estimate"], full[r["scan"]]) else np.nan) for r in rows
               if not r["id"].endswith(":0:0") and r["scan"] in full]
        timing = np.median([r[mode]["seconds"] for r in rows if not r["id"].endswith(":0:0")])
        print(f"| {label} | {len(err)} | {stats(err)} | {timing:.2f} |")
        if full.get("i13-159815") is not None:
            ref_rows.append((label, full["i13-159815"]))
    if ref_rows:
        ref = entries["i13-159815"]["reference_px"]
        print(f"\nI13 159815 uncropped band against the beamline's Savu record ({ref:+.1f} px): "
              + "; ".join(f"{lbl} {v:+.2f}" for lbl, v in ref_rows) + ".")


def figure(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=True)
    style = {"tomojax": ("#1f5fbf", "o", "TomoJAX"), "algotom": ("#d0632a", "s", "Algotom Vo"), "tomopy": ("#3b9a4a", "^", "TomoPy Vo")}
    for ax, (modes, title) in zip(axes, ((("default", "default", "default"), "Documented defaults"),
                                         (("joint", "wide", "wide"), "TomoJAX joint; Vo searching ±0.46 n"))):
        for (lib, (color, mark, name)), mode in zip(style.items(), modes):
            rows = [r for r in load(lib) if r["set"] == "synthetic"]
            if not rows:
                continue
            x = [SCANS[r["id"]]["center_px"] / SCANS[r["id"]]["n"] for r in rows]
            y = [(r[mode]["estimate"] if r[mode]["estimate"] is not None and np.isfinite(r[mode]["estimate"]) else np.nan) / SCANS[r["id"]]["n"] for r in rows]
            ax.plot(x, y, mark, color=color, ms=4, alpha=0.8, mfc=color if lib == "tomojax" else "none", label=name)
        ax.plot([-0.47, 0.47], [-0.47, 0.47], "k-", lw=0.6)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("true axis offset / detector width")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("estimated axis offset / detector width")
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def clean_check():
    """Vo's setup on clean renders of the same scans (results/heldout-clean from vo_check.py)."""
    base = R.parent / "heldout-clean"
    if not base.exists():
        return
    print("\n#### Setup check: the same scans rendered without noise, flats or rings\n")
    print("| Method | Subset | Scans | Median abs. error (px) | Worst | Within 1 px |")
    print("|---|---|---:|---:|---:|---:|")
    for lib, mode, label in METHODS:
        files = sorted(base.glob(f"{lib}-s*.json"))
        rows = [r for f in files for r in json.loads(f.read_text()) if mode in r]
        if len(rows) < len(SCANS):
            continue
        for name, keep in (("inside the default window, object in the field",
                            lambda r: inside(lib, SCANS[r["id"]]) and not r["truncated"]),
                           ("Axis-offset magnitude ≤ 0.1 n, object in the field", lambda r: abs(r["truth"]) <= 0.1 * r["n"] and not r["truncated"]),
                           ("all", lambda r: True)):
            sub = [r for r in rows if keep(r)]
            if not sub:
                continue
            e = np.abs([r[mode]["estimate"] - r["truth"] for r in sub])
            print(f"| {label} | {name} | {len(sub)} | {np.median(e):.2f} | {np.max(e):.1f} | {(e <= 1).sum()} |")


def setup_ranges():
    """Search width against recovery on clean renders (vo_range.py), and windows centred on the truth."""
    base = R.parent / "heldout-clean"
    for lib in ("algotom", "tomopy"):
        f = base / f"range-{lib}.json"
        if not f.exists():
            continue
        rows = json.loads(f.read_text())
        keys = list(rows[0]["est"])
        print(f"\n#### {dict(algotom='Algotom', tomopy='TomoPy')[lib]} Vo on clean renders with the axis within 0.1 n, by search half-width (estimated offset, px)\n")
        print("| Scan | Columns | True offset (px) | " + " | ".join("default" if k == "default" else f"±{k} n" for k in keys) + " |")
        print("|---|---:|---:|" + "---:|" * len(keys))
        for r in rows:
            print(f"| {r['id']} | {r['n']} | {r['truth']:+.2f} | " + " | ".join(f"{r['est'][k]:+.2f}" for k in keys) + " |")
    for lib in ("algotom", "tomopy"):
        f = base / f"centred-{lib}.json"
        if not f.exists():
            continue
        rows = json.loads(f.read_text())
        for name, keep in (("object in the field", lambda r: not r["truncated"]), ("object wider than the field", lambda r: r["truncated"])):
            sub = [r for r in rows if keep(r)]
            if not sub:
                continue
            e = np.abs([r["estimate"] - r["truth"] for r in sub])
            far = [r for r in sub if abs(r["truth"]) > 0.3 * r["n"]]
            ef = np.abs([r["estimate"] - r["truth"] for r in far]) if far else np.array([np.nan])
            print(f"\n{dict(algotom='Algotom', tomopy='TomoPy')[lib]} Vo, default-width window centred on the true axis, clean, {name}: {len(sub)} scans, "
                  f"median {np.median(e):.2f} px, worst {np.max(e):.1f}, {(e <= 1).sum()} within 1 px; "
                  f"of these, {len(far)} with |offset| > 0.3 n: median {np.median(ef):.2f}, {(ef <= 1).sum()} within 1 px.")


def moderate_window():
    print("\n#### Synthetic scans with the planted axis inside ±0.30 detector widths\n")
    print("This search width was selected after the earlier comparison. Times include the complete search on each scan.\n")
    print("| Method | Scans | Median abs. error (px) | 90th pct. | Worst | Within 1 px | Within 5 px | Failed | Median time (s) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for lib, mode, label in METHODS:
        if (lib, mode) != ("tomojax", "default") and not mode.startswith("moderate"):
            continue
        rows = [r for r in load(lib) if r["set"] == "synthetic" and abs(r["truth"]) <= 0.30 * SCANS[r["id"]]["n"]]
        if rows:
            timing = np.median([r[mode]["seconds"] for r in rows])
            print(f"| {label} | {len(rows)} | {stats([r[mode]['error'] for r in rows])} | {timing:.2f} |")


if __name__ == "__main__":
    synthetic()
    clean_check()
    setup_ranges()
    moderate_window()
    real()
    if len(sys.argv) > 3:
        figure(sys.argv[3])
