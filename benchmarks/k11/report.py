"""Tables and the chart from the harness results (runs on the laptop, from the pulled JSON).

    python report.py RESULTS_DIR [REGION]

RESULTS_DIR holds ``<case id>/rep<k>.json``, ``agreement.json`` and ``prepare/*.json``
as pulled from ``$W/harness/results``. Writes ``tables.md`` and ``speed-comparison.png``
into RESULTS_DIR. Times are medians over repeats with their range; a stage is blank
where the library overlaps it with the others (pipelines).
"""

import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

STAGES = ["startup", "read", "correct", "recon", "write"]
LABELS = {
    ("tomojax", "fourier", "pipeline"): "TomoJAX Fourier, streaming",
    ("tomojax", "fourier", "staged"): "TomoJAX Fourier, staged",
    ("tomojax", "fbp", "pipeline"): "TomoJAX FBP, streaming",
    ("tomojax", "fbp", "staged"): "TomoJAX FBP, staged",
    ("tomocupy", "fourierrec", "pipeline"): "tomocupy fourierrec",
    ("tomocupy", "linerec", "pipeline"): "tomocupy linerec",
    ("nabu", "fbp", "pipeline"): "Nabu FBP",
    ("httomo", "fbp", "pipeline"): "httomo FBP3d_tomobar",
    ("httomo", "lprec", "pipeline"): "httomo LPRec3d_tomobar",
    ("astra", "fbp", "staged"): "ASTRA FBP_CUDA",
    ("tigre", "fbp", "staged"): "TIGRE fbp",
    ("leap", "fbp", "staged"): "LEAP FBP",
    ("cil", "fbp", "staged"): "CIL FBP (TIGRE)",
    ("tomopy", "gridrec", "staged"): "TomoPy gridrec (CPU)",
}
ORDER = list(LABELS)


def load(root):
    reps = defaultdict(list)
    for path in glob.glob(f"{root}/*/rep*.json"):
        if not path.endswith(".failed.json"):
            r = json.load(open(path))
            if not r["case"]["params"]:
                reps[r["case"]["id"]].append(r)
    failed = {}
    for path in glob.glob(f"{root}/*/rep*.failed.json"):
        r = json.load(open(path))
        if not r["case"]["params"] and r["case"]["id"] not in reps:
            failed[r["case"]["id"]] = r
    agreement = json.load(open(f"{root}/agreement.json")) if os.path.exists(f"{root}/agreement.json") else {"cases": {}}
    prepare = {os.path.basename(p)[:-5]: json.load(open(p)) for p in glob.glob(f"{root}/prepare/*.json")}
    return reps, failed, agreement, prepare


def med(values):
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


def fmt(x, digits=0):
    return "" if x is None else f"{x:,.{digits}f}"


def summarise(runs):
    case = runs[0]["case"]
    totals = [r["total_s"] for r in runs]
    stages = {s: med([r["stages"].get(s) for r in runs]) for s in STAGES + ["pipeline", "sync"]}
    gpu_peak = med([max((g["peak_mib"] for g in r["gpu_use"]), default=None) for r in runs])
    util = med([np.mean([g["mean_util_pct"] for g in r["gpu_use"] if g["mean_util_pct"] is not None]) if r["gpu_use"] else None for r in runs])
    last_workers = [max(r["workers"], key=lambda w: w.get("durable_at", w["finished_at"])) for r in runs]
    measured = {}
    for name in STAGES + ["pipeline", "sync"]:
        values = [r["stages"][name] for r in runs if name in r["stages"]]
        if values:
            measured[name] = (min(values), max(values))
    return {
        "warmup": med([r.get("input_warmup", {}).get("seconds") for r in runs]),
        "measured": measured, "input": runs[0]["input"],
        "case": case, "n": len(runs), "total": med(totals), "lo": min(totals), "hi": max(totals),
        "stages": stages, "host_gib": med([r.get("host_peak_gib") for r in runs]),
        "gpu_gib": None if gpu_peak is None else gpu_peak / 1024, "util": util,
        # Stage times a pipeline reports itself (Nabu: read; httomo: all four, summed over ranks).
        "reported": {k: med([(w.get("reported") or {}).get(k) for w in last_workers]) for k in ("read", "correct", "recon", "write")},
        "versions": runs[0].get("versions", {}), "jobs": sorted({r["slurm_job"] for r in runs}),
        "cpus": sorted({r["cpus"] for r in runs}),
        "nodes": sorted({r["node"] for r in runs}), "split": runs[0].get("split"),
    }


def table(rows, agreement, prepare):
    head = ("| Library, method | Total (median, range, n) | Total + conversion¹ | Input warm-up² | Startup | Read | Correct | Recon | Write | "
            "Overlapped | Host GiB | GPU GiB | GPU use | Slice corr |")
    lines = [head, "|" + "---|" * 14]
    for s in rows:
        c, st = s["case"], dict(s["stages"])
        overlapped = st["pipeline"]
        write = st["write"] if c["mode"] == "staged" else st["sync"]
        if c["mode"] == "pipeline":  # the library's own figures, in italics; they overlap
            for k, v in s["reported"].items():
                if v is not None:
                    st[k] = v
            shown = {k: (f"*{fmt(st[k], 1)}*" if s["reported"].get(k) is not None else "") for k in ("read", "correct", "recon")}
            write = s["reported"]["write"] if s["reported"]["write"] is not None else st["write"]
            write_cell = f"*{fmt(write, 1)}*" if write is not None else ""
        else:
            shown = {k: fmt(st[k], 1) for k in ("read", "correct", "recon")}
            write_cell = fmt(write, 1)
        agree = agreement["cases"].get(c["id"], {})
        if agree.get("job") not in s["jobs"]:
            agree = {}
        corr = fmt(agree.get("corr"), 4) + (" (mirror)" if agree.get("mirror") else "")
        setup = 0
        if "_rowbands.h5" in s["input"] or "_nxtomo.nx" in s["input"]:
            prepared = prepare[f"{c['scan']}-rowbands"]
            setup = prepared["read_s"] + prepared["write_s"]
            if "_nxtomo.nx" in s["input"]:
                setup += prepare[f"{c['scan']}-nxtomo"]["write_s"]
        total = f"**{fmt(s['total'], 1)}** ({fmt(s['lo'], 1)}–{fmt(s['hi'], 1)}, {s['n']})"
        lines.append(
            f"| {LABELS[(c['library'], c['method'], c['mode'])]} | {total} | {fmt(s['total'] + setup, 1)} | {fmt(s['warmup'], 1)} | {fmt(st['startup'], 1)} | {shown['read']} | "
            f"{shown['correct']} | {shown['recon']} | {write_cell} | {fmt(overlapped, 1)} | "
            f"{fmt(s['host_gib'], 1)} | {fmt(s['gpu_gib'], 1)} | {fmt(s['util']) + '%' if s['util'] is not None else ''} | {corr} |"
        )
    lines += ["", "¹ Adds one measured input conversion to the median where required. ² Input warm-up ran before launch and is excluded from both totals.", ""]
    repeated = [s for s in rows if s["n"] > 1]
    if repeated:
        lines += ["Stage ranges in seconds for the last worker to flush each repeat.", "",
                  "| Method | Startup | Read | Correct | Recon | Write | Pipeline | Final sync |", "|" + "---|" * 8]
        for s in repeated:
            c = s["case"]
            label = LABELS[(c["library"], c["method"], c["mode"])]
            spans = [f"{v[0]:.1f}–{v[1]:.1f}" if (v := s["measured"].get(k)) else "" for k in STAGES + ["pipeline", "sync"]]
            lines.append("| " + " | ".join([label] + spans) + " |")
    return "\n".join(lines)


# One chart row per library and method, fastest mode of each: Fourier-type methods first.
CHART_ROWS = [
    ("tomojax", "fourier", "TomoJAX Fourier"),
    ("tomocupy", "fourierrec", "tomocupy Fourier (fourierrec)"),
    ("httomo", "lprec", "httomo log-polar (LPRec)"),
    ("tomopy", "gridrec", "TomoPy gridrec (CPU)"),
    ("tomojax", "fbp", "TomoJAX FBP"),
    ("tomocupy", "linerec", "tomocupy FBP (linerec)"),
    ("tigre", "fbp", "TIGRE FBP"),
    ("nabu", "fbp", "Nabu FBP"),
    ("astra", "fbp", "ASTRA FBP"),
    ("leap", "fbp", "LEAP FBP"),
    ("httomo", "fbp", "httomo FBP"),
    ("cil", "fbp", "CIL FBP"),
]
FOURIER_ROWS = 4


def chart(groups, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from matplotlib.ticker import ScalarFormatter

    panels = list(groups.items())
    total_rows = [row for _, panel in panels for row in panel]
    if not total_rows:
        return
    lo = min(s["lo"] for s in total_rows)
    hi = max(s["hi"] for s in total_rows)
    n = len(CHART_ROWS)
    # A gap between the Fourier group and the FBP group.
    ys = [n - j + (0.6 if j < FOURIER_ROWS else 0) for j in range(n)]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.4), sharex=True, sharey=True)
    for ax, (title, rows) in zip(axes.flat, panels):
        for (lib, method, _), y in zip(CHART_ROWS, ys):
            possible = [row for row in rows if row["case"]["library"] == lib and row["case"]["method"] == method]
            if not possible:
                continue
            s = min(possible, key=lambda row: row["total"])
            color = "#006d85" if lib == "tomojax" else "#4c5866"
            ax.hlines(y, s["lo"], s["hi"], color=color, linewidth=2)
            ax.plot([s["lo"], s["hi"]], [y, y], "|", color=color, markersize=6)
            ax.plot(s["total"], y, marker="o", markersize=5, markeredgecolor=color,
                    markerfacecolor=color if s["n"] >= 3 else "white")
            ax.annotate(f"{s['total']:.0f}", (s["hi"], y), (6, 0), textcoords="offset points",
                        va="center", fontsize=8, color=color, weight="bold" if lib == "tomojax" else "normal")
        ax.set_title(title.rsplit(", ", 1)[-1], loc="left", weight="bold", fontsize=11)
        ax.set_yticks(ys, [label for _, _, label in CHART_ROWS])
        for tick, (lib, _, _) in zip(ax.get_yticklabels(), CHART_ROWS):
            if lib == "tomojax":
                tick.set_color("#006d85")
                tick.set_weight("bold")
        ax.axhline(ys[FOURIER_ROWS - 1] - 0.8, color="#cbd5e1", linewidth=0.8)
        ax.set_ylim(min(ys) - 0.6, max(ys) + 0.6)
        ax.set_xscale("log")
        ax.set_xlim(lo / 1.35, hi * 1.65)
        ticks = [t for t in (2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000) if lo / 1.35 <= t <= hi * 1.65]
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.grid(axis="x", which="both", color="#e5e7eb", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
    fig.suptitle(panels[0][0].rsplit(", ", 1)[0], x=0.025, ha="left", weight="bold", fontsize=14)
    fig.text(0.025, 0.935, "Fourier-type methods above the line, filtered backprojection below. Each row is that method's fastest mode. "
             "Dots show medians, whiskers the repeat range."
             + (" Open dots have fewer than three repeats." if any(s["n"] < 3 for s in total_rows) else ""), fontsize=9)
    fig.supxlabel("Seconds from launch to final output flush · logarithmic scale · one-time input conversion excluded", fontsize=10)
    fig.tight_layout(rect=(0.01, 0.04, 1, 0.925))
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(root, region="full"):
    reps, failed, agreement, prepare = load(root)
    summaries = [summarise(runs) for runs in reps.values()]
    out = ["# Harness tables", ""]
    groups = defaultdict(list)
    for s in summaries:
        c = s["case"]
        groups[(c["gpu_model"], c["region"], c["gpus"] or 1)].append(s)
    for key in sorted(groups, key=lambda k: (k[0], k[1] != "full", k[2])):
        model, table_region, gpus = key
        rows = sorted(groups[key], key=lambda s: ORDER.index((s["case"]["library"], s["case"]["method"], s["case"]["mode"])))
        out += [f"## {table_region}, {gpus} x {model}", "", table(rows, agreement, prepare), ""]
        jobs = sorted({j for s in rows for j in s["jobs"]})
        cpus = ", ".join(str(c) for c in sorted({c for row in rows for c in row["cpus"]}))
        out += [f"CPU affinity {cpus} cores. Jobs {', '.join(jobs)}; nodes {', '.join(sorted({n for s in rows for n in s['nodes']}))}.", ""]
    if agreement.get("pair_details"):
        out += ["## Slice agreement", "", f"Reference: `{agreement['reference']}`. Correlations use the interior disc of row 1080.", "",
                "| Method and configuration | Native | 5 × 5 mean | Shifted grid | Orientation | Scale vs FBP |",
                "|" + "---|" * 6]
        for cid, info in sorted(agreement["cases"].items()):
            if cid in reps:
                out.append(f"| `{cid}` | {fmt(info.get('corr'),5)} | {fmt(info.get('corr_5x5'),5)} | "
                           f"{fmt(info.get('corr_shifted_grid'),5)} | {info.get('orientation','')} | {fmt(info.get('scale_vs_reference'),5)} |")
        out += ["", "Each method pair below uses one representative slice per method. The agreement JSON identifies both runs. The response column divides A’s high-to-low frequency amplitude ratio by B’s on held-out patches. A value of 1 means equal relative high-frequency amplitude.", "",
                "| Method A | Method B | Native | 5 × 5 mean | Shifted grid | Shifted + 5 × 5 | Orientation | Response A/B |", "|" + "---|" * 8]
        for names, info in sorted(agreement["pair_details"].items()):
            a, b = names.split(" | ")
            response = agreement.get("patch_response", {})
            ratio = response[a]["high_vs_low_amplitude"] / response[b]["high_vs_low_amplitude"] if a in response and b in response else None
            out.append(f"| {names} | {fmt(agreement['pairs'][names],5)} | {fmt(info.get('corr_5x5'),5)} | {fmt(info.get('corr_shifted_grid'),5)} | {fmt(info.get('corr_shifted_5x5'),5)} | {info['orientation']} | {fmt(ratio, 3)} |")
        out.append("")
    if failed:
        out += ["## Failed (no successful repeat)", ""]
        out += [f"- `{cid}`: exit {r['exit_codes']}" for cid, r in sorted(failed.items())]
        out.append("")
    if prepare:
        out += ["## Prepared inputs", ""] + [f"- `{k}`: {json.dumps(v)}" for k, v in sorted(prepare.items())] + [""]
    versions = {}
    for s in summaries:
        versions.update(s["versions"])
    out += ["## Versions", "", ", ".join(f"{k} {v}" for k, v in sorted(versions.items())), ""]
    with open(f"{root}/tables.md", "w") as f:
        f.write("\n".join(out))
    panels = {}
    for model, counts in (("v100s", (1, 4)), ("blackwell", (1, 8))):
        for n in counts:
            rows = groups.get((model, region, n), [])  # TomoPy (CPU) sits with the one-GPU runs
            name = "Tesla V100S" if model == "v100s" else "RTX PRO 6000 Blackwell"
            size = "full volume (2160 x 2560 x 2560)" if region == "full" else f"{region} (256 x 2560 x 2560)"
            panels[f"k11-52544, {size}, {n} x {name}"] = rows
    chart(panels, f"{root}/speed-comparison{'' if region == 'full' else '-' + region}.png")


if __name__ == "__main__":
    main(*sys.argv[1:3])
