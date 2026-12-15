"""Tables, equal-error times and figures from the pulled rc20 comparison JSON (laptop).

    python report20.py RESULTS_DIR FIG_DIR > tables.md
    (also writes RESULTS_DIR/summary.json)
"""

from __future__ import annotations

import json
import math
import statistics as st
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, F = Path(sys.argv[1]), Path(sys.argv[2])
F.mkdir(parents=True, exist_ok=True)
LIBS = ["tomojax", "astra", "tigre", "leap", "cil"]
NAMES = {"tomojax": "TomoJAX", "astra": "ASTRA", "tigre": "TIGRE", "leap": "LEAP", "cil": "CIL"}
COLORS = {"tomojax": "#1f5fbf", "astra": "#d0632a", "tigre": "#3b9a4a", "leap": "#8a4fbf", "cil": "#7a7a7a"}
# SIRT variants: (library, relax tag, label)
SIRT = [("tomojax", "", "TomoJAX (1.75, its default)"), ("astra", "relax1.75", "ASTRA, Relaxation 1.75"),
        ("astra", "", "ASTRA, default (1)"), ("tigre", "relax1.75", "TIGRE, lmbda 1.75"), ("tigre", "", "TIGRE, default (1)"),
        ("leap", "", "LEAP (fixed 0.9)"), ("cil", "relax1.75", "CIL, relaxation 1.75"), ("cil", "", "CIL, default (1)")]
SUMMARY: dict = {}


def load(case, label):
    p = R / case / f"{label}.json"
    return json.loads(p.read_text()) if p.exists() else None


def med(xs):
    return st.median(xs) if xs else None


def fmt(x, d=3):
    if x is None or (isinstance(x, float) and x != x):
        return "—"
    if abs(x) >= 100:
        return f"{x:.0f}"
    if abs(x) >= 10:
        return f"{x:.1f}"
    return f"{x:.{d}g}"


def ekey(case):
    return "error_walnut" if case.startswith("walnut") else "error_fov"


def label(lib, method, relax, tag):
    return "-".join(filter(None, [lib, method, relax, tag]))


def timed(case, lib, method, relax=""):
    """Interleaved repeats r1..r3: seconds, peak, error at the budget."""
    secs, peaks, err, iters = [], [], None, None
    for r in (1, 2, 3):
        d = load(case, label(lib, method, relax, f"r{r}"))
        if not d:
            continue
        for row in d["rows"]:
            secs.append(row["seconds"])
            peaks.append(row["gpu_peak_gib"])
            iters = row.get("iterations")
            if ekey(case) in row:
                err = row[ekey(case)]
    return secs, (max(peaks) if peaks else None), err, iters


def curve(case, lib, method, relax=""):
    d = load(case, label(lib, method, relax, "curve"))
    if not d:
        return []
    return sorted(((r["iterations"], r["seconds"], r[ekey(case)]) for r in d["rows"] if ekey(case) in r))


def time_to(points, target):
    """Interpolated (iterations, seconds) at which a from-zero solve first reaches ``target``."""
    prev = None
    for k, s, e in points:
        if e <= target:
            if prev is None or prev[2] <= target:
                return k, s, k > 1  # At one update the measured from-zero solve is the first possible crossing.
            k0, s0, e0 = prev
            f = (math.log(e0) - math.log(target)) / (math.log(e0) - math.log(e))
            return k0 + f * (k - k0), s0 + f * (s - s0), False
        prev = (k, s, e)
    return None


def table_fdk(case, title):
    method = "FBP" if case.startswith("lamino") else "FDK"
    print(f"\n**{method}, {title}**\n")
    print("| Library | Warm (s) | First call in a fresh process (s) | Peak GPU (GiB) | Error |")
    print("|---|---:|---:|---:|---:|")
    out = {}
    for lib in LIBS:
        warm, cold, peak, error = [], [], [], None
        for r in (1, 2, 3):
            d = load(case, f"{lib}-fdk-r{r}")
            for row in (d or {}).get("rows", []):
                (cold if row["cold"] else warm).append(row["seconds"])
                peak.append(row["gpu_peak_gib"])
                error = row.get(ekey(case), row.get("error"))
        if warm:
            out[lib] = {"warm": med(warm), "cold": med(cold), "peak": max(peak), "error": error,
                        "warm_range": [min(warm), max(warm)]}
            print(f"| {NAMES[lib]} | {fmt(med(warm))} | {fmt(med(cold))} | {fmt(max(peak))} | {fmt(error, 4)} |")
    SUMMARY.setdefault(case, {})["fdk"] = out


def table_cgls(case, title, budget=20):
    print(f"\n**CGLS, {title}**\n")
    print(f"| Library | {budget} iterations (s), median [runs] | Peak GPU (GiB) | Error at {budget} | Lowest error on the curve (iterations) |")
    print("|---|---:|---:|---:|---:|")
    out = {}
    for lib in LIBS:
        secs, peak, err, _ = timed(case, lib, "cgls")
        if not secs:
            continue
        c = curve(case, lib, "cgls")
        best = min(c, key=lambda p: p[2]) if c else None
        out[lib] = {"seconds": med(secs), "runs": len(secs), "range": [min(secs), max(secs)], "peak": peak, "error": err,
                    "best": best and {"error": best[2], "iterations": best[0]}}
        b = f"{fmt(best[2], 4)} ({best[0]})" if best else "—"
        print(f"| {NAMES[lib]} | {fmt(med(secs))} [{len(secs)}] | {fmt(peak)} | {fmt(err, 4)} | {b} |")
    SUMMARY.setdefault(case, {})["cgls"] = out


def table_sirt(case, title, budget=50):
    print(f"\n**SIRT (nonnegative), {title}**\n")
    print(f"| Library and relaxation | {budget} iterations (s), median [runs] | Peak GPU (GiB) | Error at {budget} | Lowest error on the curve (iterations) |")
    print("|---|---:|---:|---:|---:|")
    out = {}
    for lib, relax, name in SIRT:
        secs, peak, err, _ = timed(case, lib, "sirt", relax)
        c = curve(case, lib, "sirt", relax)
        # On the two large grids some default-relaxation settings appear only in
        # the curve job. Its 50-iteration point is also a matched-budget observation.
        if not secs and c:
            d = load(case, label(lib, "sirt", relax, "curve"))
            for r in d["rows"]:
                if r.get("iterations") == budget and ekey(case) in r:
                    secs, peak, err = [r["seconds"]], r["gpu_peak_gib"], r[ekey(case)]
                    break
        if not secs and not c:
            continue
        best = min(c, key=lambda p: p[2]) if c else None
        out[f"{lib}-{relax}"] = {"label": name, "runs": len(secs), "seconds": med(secs), "peak": peak, "error": err,
                                 "best": best and {"error": best[2], "iterations": best[0]}}
        b = f"{fmt(best[2], 4)} ({best[0]})" if best else "—"
        print(f"| {name} | {fmt(med(secs))} [{len(secs)}] | {fmt(peak)} | {fmt(err, 4)} | {b} |")
    SUMMARY.setdefault(case, {})["sirt"] = out


def defaults(case):
    rows = []
    for tag in ("", "r1", "r2", "r3"):  # not "fista": the TV plan's own default runs
        d = load(case, label("tomojax", "default", "", tag))
        if d:
            rows += d["rows"]
    out = {}
    for m in ("cgls", "sirt", "fista"):
        rs = [r for r in rows if r["method"] == m]
        if rs:
            warm = [r["seconds"] for r in rs if not r["cold"]] or [r["seconds"] for r in rs]
            out[m] = {"seconds": med(warm), "error": rs[-1].get(ekey(case)), "iterations": rs[-1].get("effective_iterations"),
                      "termination": rs[-1].get("termination"), "acceleration": rs[-1].get("acceleration"),
                      "peak": max(r["gpu_peak_gib"] for r in rs), "warm": any(not r["cold"] for r in rs)}
    SUMMARY.setdefault(case, {})["tomojax_default"] = out
    return out


def equal_error(case, title):
    """Time for each library to reach a common error: the worst library's lowest error on its curve."""
    out = {}
    methods = {"cgls": [(lib, "", NAMES[lib]) for lib in LIBS], "sirt": SIRT,
               "fista": [(lib, "", NAMES[lib]) for lib in ("tomojax", "tigre", "cil")]}
    for method, variants in methods.items():
        curves = {f"{lib}-{relax}": (name, lib, curve(case, lib, method, relax)) for lib, relax, name in variants}
        curves = {k: v for k, v in curves.items() if v[2]}
        if len(curves) < 2:
            continue
        # Choose the hardest target that every library reached with at least one setting.
        best_error = {}
        for _, lib, pts in curves.values():
            best_error[lib] = min(best_error.get(lib, math.inf), *(e for _, _, e in pts))
        target = max(best_error.values())
        print(f"\n**{method.upper()} at equal error, {title}: time to reach {target:.4g} (the highest of the libraries' lowest errors)**\n")
        print("| Library | Iterations to reach it | Time (s) | Against TomoJAX |")
        print("|---|---:|---:|---:|")
        res = {}
        for key, (name, lib, pts) in curves.items():
            hit = time_to(pts, target)
            res[key] = hit and {"label": name, "iterations": hit[0], "seconds": hit[1], "at_first_budget": hit[2]}
        tj = res.get("tomojax-") or {}
        for key, v in sorted(res.items(), key=lambda kv: kv[1]["seconds"] if kv[1] else 1e18):
            if not v:
                print(f"| {curves[key][0]} | — | target not reached | — |")
                continue
            ratio = f"{v['seconds'] / tj['seconds']:.2f}×" if tj and not (v["at_first_budget"] or tj["at_first_budget"]) else "—"
            le = "≤ " if v["at_first_budget"] else ""
            print(f"| {v['label']} | {le}{v['iterations']:.0f} | {le}{fmt(v['seconds'])} | {ratio} |")
        out[method] = {"target": target, "times": res}
        # A weakly converged library may set a loose all-library target.
        # Also show the lowest error attained by TomoJAX and any competing library.
        peers = [e for lib, e in best_error.items() if lib != "tomojax"]
        if "tomojax" in best_error and peers:
            harder = max(best_error["tomojax"], min(peers))
            if harder < target and not math.isclose(harder, target):
                reached = {}
                print(f"\nAt the tightest shared error ({harder:.4g}), the measured curves give:\n")
                print("| Configuration | Estimated seconds |\n|---|---:|")
                for key, (name, lib, pts) in curves.items():
                    hit = time_to(pts, harder)
                    if hit is None:
                        print(f"| {name} | target not reached |")
                        continue
                    reached[key] = {"label": name, "iterations": hit[0], "seconds": hit[1], "at_first_budget": hit[2]}
                    print(f"| {name} | {'≤ ' if hit[2] else ''}{fmt(hit[1])} |")
                out[method]["tightest_shared"] = {"target": harder, "times": reached}
        fig, ax = plt.subplots(figsize=(6, 4))
        for key, (name, lib, pts) in curves.items():
            ax.plot([p[1] for p in pts], [p[2] for p in pts], "o-" if "relax" not in key and lib != "tomojax" and method == "sirt" and lib in ("astra", "tigre", "cil") else "s-",
                    color=COLORS[lib], alpha=1.0 if (lib == "tomojax" or "relax" in key or method == "cgls" or lib == "leap") else 0.45, label=name, ms=4)
        ax.axhline(target, color="k", lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("time of a solve from zero (s)")
        ax.set_ylabel("relative error against truth")
        ax.set_title(f"{method.upper()}, {title}")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(F / f"equal-error-{method}-{case}.png", dpi=110)
        plt.close(fig)
    SUMMARY.setdefault(case, {})["equal_error"] = out


def table_adjoint(cases):
    print("\n**Adjoint mismatch |⟨Ax, y⟩ − ⟨x, Aᵀy⟩| relative (one positive draw; range over three Gaussian draws)**\n")
    print("| Library | " + " | ".join(f"{c} positive | {c} signed (range)" for c in cases) + " |")
    print("|---|" + "---:|---:|" * len(cases))
    out = {}
    for lib in LIBS:
        cells, any_ = [], False
        for case in cases:
            d = load(case, f"{lib}-adjoint")
            if not d:
                cells += ["—", "—"]
                continue
            any_ = True
            pos = [r["mismatch"] for r in d["rows"] if r["probe"] == "positive"]
            gs = [r["mismatch"] for r in d["rows"] if r["probe"] == "gaussian"]
            out.setdefault(lib, {})[case] = {"positive": pos, "gaussian": gs}
            cells += [f"{pos[0]:.1e}" if pos else "—", f"{min(gs):.1e} – {max(gs):.1e}" if gs else "—"]
        if any_:
            print(f"| {NAMES[lib]} | " + " | ".join(cells) + " |")
    SUMMARY["adjoint"] = out


def table_check(cases):
    print("\n**Forward projection of the truth against the exact data (relative L2)**\n")
    print("| Library | " + " | ".join(cases) + " |")
    print("|---|" + "---:|" * len(cases))
    for lib in LIBS:
        cells = []
        for case in cases:
            d = load(case, f"{lib}-check")
            cells.append(f"{d['fp_vs_exact']:.4f}" if d else "—")
        if any(c != "—" for c in cells):
            print(f"| {NAMES[lib]} | " + " | ".join(cells) + " |")


def tv():
    print("\n**TomoJAX FISTA-TV error against the TV weight, 100 iterations (weight as a multiple of the automatic one)**\n")
    print("| Case | Automatic weight | 0.1× | 0.2× | 0.5× | 1× | 2× | 5× | 10× | Best factor | Default run (error, iterations, s) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    out = {}
    for case in ("par512", "lamino512", "cone512", "walnut-sparse20"):
        d = load(case, "tomojax-fista-sweep")
        if not d or not d["rows"]:
            continue
        auto = d["auto"]["weight"]
        errs = {round(r["weight"] / auto, 3): (r[ekey(case)], r["seconds"]) for r in d["rows"]}
        facs = [0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0]
        best = min(errs, key=lambda f: errs[f][0])
        dd = load(case, "tomojax-default-fista") or {"rows": []}
        dr = [r for r in dd["rows"] if r["method"] == "fista"]
        dcell = f"{dr[-1][ekey(case)]:.4g} ({dr[-1].get('effective_iterations'):.0f}, {dr[-1]['seconds']:.0f} s)" if dr else "—"
        out[case] = {"auto": auto, "errors": {str(k): v for k, v in errs.items()}, "best_factor": best, "default": dr[-1] if dr else None}
        print(f"| {case} | {auto:.3g} | " + " | ".join(fmt(errs.get(f, (None,))[0], 4) for f in facs) + f" | {best:g}× | {dcell} |")
    if out:
        fig, ax = plt.subplots(figsize=(6, 3.8))
        for name, result in out.items():
            settings = sorted((float(f), err[0]) for f, err in result["errors"].items())
            baseline = result["errors"].get("1.0")
            if baseline:
                ax.plot([f for f, _ in settings], [e / baseline[0] for _, e in settings], "o-", label=name)
        ax.axhline(1, color="0.5", linestyle=":", linewidth=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("TV weight / automatic weight")
        ax.set_ylabel("Relative L2 error / error at automatic weight")
        ax.set_title("TomoJAX FISTA-TV, 100 iterations")
        ax.legend()
        fig.tight_layout()
        fig.savefig(F / "tv-weight.png", dpi=130)
        plt.close(fig)
    # Cross-library at the best weight on cone512
    print("\n**FISTA-TV across libraries on the 512³ cone scan, each at its lowest measured reconstruction error in the weight sweep**\n")
    print("| Library | Iterations | Weight | Error | Time (s) | Peak GPU (GiB) |")
    print("|---|---:|---:|---:|---:|---:|")
    sw = load("cone512", "tomojax-fista-sweep")
    if sw and sw["rows"]:
        b = min(sw["rows"], key=lambda r: r["error_fov"])
        print(f"| TomoJAX (best of sweep) | 100 | {b['weight']:.2g} | {b['error_fov']:.4g} | {b['seconds']:.0f} | {b['gpu_peak_gib']:.2f} |")
        a = sw["auto"]
        print(f"| TomoJAX (default stopping and weight, first call) | {a['iterations']:.0f} | {a['weight']:.2g} | {a['error_fov']:.4g} | {a['seconds_cold']:.0f} | {a['gpu_peak_gib']:.2f} |")
        out["cone512_tomojax_best"] = b
    for lib in ("tigre", "cil"):
        rows = [r for tag in ("best", "sweep") for r in (load("cone512", f"{lib}-fista-{tag}") or {}).get("rows", []) if "error_fov" in r]
        if rows:
            r = min(rows, key=lambda x: x["error_fov"])
            out[f"cone512_{lib}_sweep"] = {str(x["weight"]): x["error_fov"] for x in rows}
            out[f"cone512_{lib}"] = r
            print(f"| {NAMES[lib]} | {r['iterations']} | {r['weight']:g} | {r['error_fov']:.4g} | {r['seconds']:.0f} | {r['gpu_peak_gib']:.2f} |")
    print("\n**Cone 512³ FISTA-TV at matched iteration counts and the selected weights**\n")
    print("| Iterations | Library | Weight | Time (s) | Error | Peak GPU (GiB) |")
    print("|---:|---|---:|---:|---:|---:|")
    for budget in (1, 5, 10, 25, 50, 100):
        for lib in ("tomojax", "tigre", "cil"):
            d = load("cone512", f"{lib}-fista-curve") or {}
            for r in d.get("rows", []):
                if r.get("iterations") == budget and "error_fov" in r:
                    print(f"| {budget} | {NAMES[lib]} | {r['weight']:.3g} | {fmt(r['seconds'])} | {r['error_fov']:.4f} | {r['gpu_peak_gib']:.2f} |")
    SUMMARY["tv"] = out


if __name__ == "__main__":
    cases = [("cone512", "512³ circular cone"), ("cone1024", "1024³ circular cone"), ("walnut", "FIPS Walnut 1, three orbits"),
             ("lamino512", "512 × 512 × 128 laminography"), ("lamino1024", "1024 × 1024 × 256 laminography")]
    for case, title in cases:
        if not (R / case).exists():
            continue
        print(f"\n### {title}\n")
        table_fdk(case, title)
        table_cgls(case, title)
        table_sirt(case, title)
        d = defaults(case)
        if d:
            print(f"\nTomoJAX with default settings ({title}), warm where available: " + "; ".join(
                f"{m.upper()} {v['error']:.4g} after {v['iterations']:.0f} iterations ({v['termination']}) in {v['seconds']:.1f} s"
                for m, v in d.items() if v["error"] is not None and v["iterations"] is not None))
        equal_error(case, title)
    table_check([c for c, _ in cases if (R / c).exists()])
    table_adjoint([c for c in ("cone512", "cone1024", "walnut", "lamino512") if (R / c).exists()])
    tv()
    (R / "summary.json").write_text(json.dumps(SUMMARY, indent=1, allow_nan=False))
