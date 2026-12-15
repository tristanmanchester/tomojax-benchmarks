"""Generate the rc20 parallel-beam tables from the interleaved timing series.

    python summarize.py > speed-tables.md

harness/ is the all-library run. tuning/ repeats calibrated TomoJAX and
tomocupy in the same job with the chunk settings that fit each GPU in the pilot.
filters/ compares window choices. All three directories contain the original one-JSON-per-launch records.
"""

from collections import defaultdict
import json
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
SETUPS = ("1xv100s", "4xv100s", "1xblackwell", "8xblackwell")
NAMES = {
    "tomojax-fourier": "TomoJAX Fourier",
    "tomojax-fourier-ramp": "TomoJAX Fourier (ramp)",
    "tomojax-fourier-shepp-logan": "TomoJAX Fourier (Shepp–Logan)",
    "tomojax-fbp": "TomoJAX FBP",
    "tomocupy-fourierrec": "tomocupy fourierrec",
    "tomocupy-fourierrec-parzen": "tomocupy fourierrec (Parzen)",
    "tomocupy-lprec": "tomocupy lprec",
    "tomocupy-linerec": "tomocupy linerec",
    "tomopy-gridrec": "TomoPy gridrec (40 CPU cores)",
    "httomo-lprec": "httomo LPRec",
    "httomo-fbp": "httomo FBP",
    "astra-fbp": "ASTRA FBP",
    "tigre-fbp": "TIGRE FBP",
    "leap-fbp": "LEAP FBP",
    "cil-fbp": "CIL FBP",
    "nabu-fbp": "Nabu FBP",
    "nabu-hbp": "Nabu HBP",
}


def read(series):
    cells = defaultdict(list)
    for folder in sorted((HERE / series).glob("k11-52544-*")):
        files = [folder / f"rep{r}.json" for r in (1, 2, 3)]
        if not all(p.is_file() for p in files):
            continue
        reps = [json.loads(p.read_text()) for p in files]
        case = reps[0]["case"]
        region, lib = case["region"], case["library"]
        if region not in ("full", "band256") or "shift" in dict(case["params"]):
            continue
        if lib == "tomojax-nexus":
            continue  # The raw K11 CLI input has no fitted axis. The Python worker sets it.
        assert [x["rep"] for x in reps] == [1, 2, 3]
        assert all(x["case"] == case and x["status"] == "ok" for x in reps)
        assert len({(x["node"], x["slurm_job"], x["cpus"]) for x in reps}) == 1
        nsino = dict(case["params"]).get("nsino", 8)
        route = (
            f"chunk {nsino}"
            if lib == "tomocupy"
            else "native"
            if lib.endswith("-native")
            else "row split"
            if reps[0]["split"] == "rows"
            else reps[0]["split"]
        )
        key = lib.removesuffix("-native") + "-" + case["method"]
        setup = f"{case['gpus'] or 1}x{case['gpu_model']}"
        seconds = [x["total_s"] for x in reps]
        gpus = [max((g["peak_mib"] for g in x["gpu_use"]), default=0) / 1024 for x in reps]
        cells[region, setup, key].append(
            dict(
                id=folder.name,
                series=series,
                job=reps[0]["slurm_job"],
                node=reps[0]["node"],
                seconds=seconds,
                median=median(seconds),
                route=route,
                gpu_gib=max(gpus),
                host_gib=max(x["host_peak_gib"] for x in reps),
            )
        )
    return cells


def meets_quality(ours, other):
    return (
        ours["rel_l2"] <= other["rel_l2"] * 1.02
        and ours["noise"] <= other["noise"] * 1.02
        and ours["edge_10_90_px"] <= other["edge_10_90_px"]
        and abs(ours["small_disk_contrast"] - 1) <= abs(other["small_disk_contrast"] - 1) + 0.02
    )


def main():
    q = json.loads((HERE / "harness/quality.json").read_text())
    extra = HERE / "filters/quality.json"
    if extra.exists():
        q.update(json.loads(extra.read_text()))
    quality_by_model = {
        model: {
            v["library"] + "-" + v["method"]: v for v in q.values() if v.get("gpu_model") == model
        }
        for model in ("v100s", "blackwell")
    }
    quality = quality_by_model["v100s"]
    series = {s: read(s) for s in ("harness", "tuning", "filters")}
    result = {
        "quality": quality,
        "quality_by_model": quality_by_model,
        "setups": SETUPS,
        "names": NAMES,
        "series": {},
        "comparisons": [],
    }
    prep = json.loads((HERE / "harness/prepare/k11-52544-rowbands.json").read_text())
    print(
        f"Median seconds from launch through fsync. The reused copy originally took {prep['read_s'] + prep['write_s']:.1f} s to prepare for ASTRA, CIL, LEAP, Nabu, TIGRE, TomoPy and tomocupy. Nabu also used a 0.1 s NXtomo wrapper.\n"
    )
    for s, cells in series.items():
        by_region = result["series"][s] = {}
        for region in ("full", "band256"):
            rows = by_region[region] = {setup: {} for setup in SETUPS}
            for (reg, setup, key), modes in cells.items():
                if reg == region:
                    rows[setup][key] = min(modes, key=lambda x: x["median"]) | {"modes": modes}
            if not any(rows.values()):
                continue
            print(f"## {region}, {s}\n")
            print(
                "| Library and method | One-time preparation (s) | "
                + " | ".join(SETUPS)
                + " | Relative L2 | Noise | Edge width (px) | 3 px disk contrast |"
            )
            print("|---|" + "---:|" * 9)
            for key, name in NAMES.items():
                if not any(key in r for r in rows.values()):
                    continue
                times = []
                for setup in SETUPS:
                    r = rows[setup].get(key)
                    if r is None:
                        times.append("—")
                        continue
                    a = r["seconds"]
                    route = f", {r['route']}" if len(r["modes"]) > 1 else ""
                    times.append(f"{r['median']:.2f} ({min(a):.2f}–{max(a):.2f}{route})")
                metrics = [
                    f"{quality[key][k]:.3f}" if key in quality else "—"
                    for k in ("rel_l2", "noise", "edge_10_90_px", "small_disk_contrast")
                ]
                prep_seconds = (
                    0
                    if key.startswith(("tomojax-", "httomo-"))
                    else 96.1
                    if key.startswith("nabu-")
                    else 96.0
                )
                print("| " + " | ".join([name, f"{prep_seconds:g}", *times, *metrics]) + " |")
            print()
    # Among the measured competitors take the fastest median. Compare with
    # TomoJAX in exactly that job; include all three TomoJAX settings where timed.
    print("## Fastest competing method and its paired TomoJAX time\n")
    print(
        "| Region | Setup | Fastest other (s) | Fastest TomoJAX (s) | Ratio | TomoJAX at comparable or better phantom error and resolution (s) | Ratio |"
    )
    print("|---|---|---|---|---:|---|---:|")
    for region in ("full", "band256"):
        for setup in SETUPS:
            pool = [
                (k, r) for data in result["series"].values() for k, r in data[region][setup].items()
            ]
            others = [(k, r) for k, r in pool if not k.startswith("tomojax-")]
            if not others:
                continue
            other, fastest = min(others, key=lambda x: x[1]["median"])
            paired = [
                (k, r) for k, r in pool if k.startswith("tomojax-") and r["job"] == fastest["job"]
            ]
            if not paired:
                raise ValueError(f"No paired TomoJAX timing for {fastest['id']}")
            mine, mt = min(paired, key=lambda x: x[1]["median"])
            device = setup.split("x", 1)[1]
            # CPU gridrec uses the CPU of the matching GPU node type.
            scores = quality_by_model[device]
            oq = scores.get(other)
            quality_device = device
            if oq is None or any(k not in scores for k, _ in paired):
                # If only Volta was rescored, label the source in the published comparison.
                scores = quality
                oq = scores.get(other)
                quality_device = "v100s"
            # L2 and noise may be up to 2% higher, the measured edge must be the same width
            # or sharper. Small-disk contrast deviation may increase by at most 0.02.
            matched = [
                (k, r)
                for k, r in paired
                if oq
                and k in scores
                and meets_quality(scores[k], oq)
            ]
            eq = min(matched, key=lambda x: x[1]["median"]) if matched else None
            ratio = fastest["median"] / mt["median"]
            eq_ratio = fastest["median"] / eq[1]["median"] if eq else None
            ratios = (
                [a / b for a, b in zip(fastest["seconds"], eq[1]["seconds"], strict=True)]
                if eq
                else []
            )
            result["comparisons"].append(
                dict(
                    region=region,
                    setup=setup,
                    job=fastest["job"],
                    quality_device=quality_device,
                    series=fastest["series"],
                    other=other,
                    other_s=fastest["median"],
                    tomojax=mine,
                    tomojax_s=mt["median"],
                    ratio=ratio,
                    matched_ratios_by_repeat=ratios,
                    matched=eq[0] if eq else None,
                    matched_s=eq[1]["median"] if eq else None,
                    matched_ratio=eq_ratio,
                )
            )
            if not eq:
                for key, candidate in sorted(others, key=lambda x: x[1]["median"]):
                    matches = [
                        (k, r) for k, r in pool
                        if k.startswith("tomojax-") and r["job"] == candidate["job"]
                        and key in scores and k in scores and meets_quality(scores[k], scores[key])
                    ]
                    if matches:
                        k, r = min(matches, key=lambda x: x[1]["median"])
                        result["comparisons"][-1]["fastest_comparable"] = {
                            "other": key, "other_s": candidate["median"], "tomojax": k,
                            "tomojax_s": r["median"], "job": candidate["job"],
                            "ratio": candidate["median"] / r["median"],
                            "ratios_by_repeat": [a / b for a, b in zip(candidate["seconds"], r["seconds"], strict=True)],
                        }
                        break
            eqcell = f"{NAMES[eq[0]]} {eq[1]['median']:.2f} | {eq_ratio:.2f}×" if eq else "— | —"
            print(
                f"| {region} | {setup} | {NAMES[other]} {fastest['median']:.2f} | {NAMES[mine]} {mt['median']:.2f} | {ratio:.2f}× | {eqcell} |"
            )
    print("\n## Peak memory of the fastest measured configuration of each method\n")
    print(
        "Cells give GPU GiB on the busiest card / host GiB for the worker processes. Each figure is the largest across the three repeats. Host memory sums the high-water marks reported by the top-level workers (the larger of self and child RSS per worker). Peaks can occur at different times, and this measure does not sum concurrent child processes. CPU gridrec uses host memory only.\n"
    )
    for region in ("full", "band256"):
        print(f"### {region}\n")
        print("| Library and method | " + " | ".join(SETUPS) + " |")
        print("|---|" + "---:|" * 4)
        for key, name in NAMES.items():
            cells = []
            for setup in SETUPS:
                configs = [
                    cols[region][setup][key]
                    for cols in result["series"].values()
                    if key in cols[region][setup]
                ]
                if not configs:
                    cells.append("—")
                    continue
                r = min(configs, key=lambda x: x["median"])
                gpu = "—" if key == "tomopy-gridrec" else f"{r['gpu_gib']:.1f}"
                cells.append(f"{gpu} / {r['host_gib']:.1f}")
            if any(cell != "—" for cell in cells):
                print("| " + " | ".join([name, *cells]) + " |")
        print()
    print("\n## Raw NeXus CLI, detector midpoint\n")
    print(
        "The standalone command read the beamline file without the fitted 2.383-pixel center correction. Times below record output-route behavior. Their geometry differs from the calibrated head-to-head runs.\n"
    )
    print("| Region | Method | " + " | ".join(SETUPS) + " |")
    print("|---|---|" + "---:|" * 4)
    for region in ("full", "band256"):
        for method in ("fourier", "fourier-ramp", "fbp"):
            cells = []
            for setup in SETUPS:
                base = (
                    HERE / "harness" / f"k11-52544-{region}-tomojax-nexus-{method}-pipeline-{setup}"
                )
                times = [
                    json.loads(p.read_bytes())["total_s"]
                    for p in sorted(base.glob("rep[123].json"))
                ]
                cells.append(f"{median(times):.2f}" if len(times) == 3 else "—")
            print("| " + " | ".join([region, method, *cells]) + " |")
    (HERE / "speed.json").write_text(json.dumps(result, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
