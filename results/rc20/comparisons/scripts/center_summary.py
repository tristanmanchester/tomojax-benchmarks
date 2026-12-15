"""Summarize accuracy and median fit time from the paired center-finding jobs."""

from collections import defaultdict
import csv
import json
from pathlib import Path
from statistics import median

import numpy as np

E = Path(__file__).resolve().parents[2]
J = E / "comparisons/json"
D = J / "centre"
FROZEN = E.parents[1] / "datasets/centers/manifest.json"
REF = E.parents[1] / "datasets/centers/centers.csv"
NAMES = {"tomojax": "TomoJAX", "tomopy": "TomoPy", "algotom": "Algotom"}
data = defaultdict(dict)


def read(path):
    return json.loads(path.read_text())


def record(group, label, pairs):
    errs = np.abs(np.asarray([p[0] for p in pairs], float))
    valid = np.isfinite(errs)
    # Failures count against the within-one-pixel fraction and the percentiles.
    # A null order statistic means the statistic falls among the failures.
    errs = np.sort(np.where(valid, errs, np.inf))

    def finite(x):
        return float(x) if np.isfinite(x) else None

    data[group][label] = dict(
        n=len(errs),
        failed=int((~valid).sum()),
        within1=int((errs <= 1).sum()),
        median_px=finite(np.median(errs)),
        worst_px=finite(errs[-1]),
        seconds=median(p[1] for p in pairs),
    )


def run():
    manifest = read(FROZEN)
    ids = {s["id"] for s in manifest["scans"]} | {
        f"{s['id']}:{left}:{right}" for s in manifest["real"] for left, right in s["crops"]
    }
    for lib, name in NAMES.items():
        rows = [r for f in sorted((J / "heldout-paired").glob(f"{lib}-s*.json")) for r in read(f)]
        if rows:
            assert len(ids) == len(rows) and {r["id"] for r in rows} == ids, (
                f"Incomplete paired held-out runs for {lib}"
            )
            for mode in (
                ("default", "joint") if lib == "tomojax" else ("default", "moderate", "wide", "default_all_cpus", "moderate_all_cpus", "wide_all_cpus")
            ):
                label = f"{name} {mode.replace('_all_cpus', ', ten cores')}"
                syn = [r for r in rows if r["set"] == "synthetic"]
                real = [r for r in rows if r["set"] == "real"]
                record(
                    "Held-out synthetic scans",
                    label,
                    [(r[mode]["error"], r[mode]["seconds"]) for r in syn],
                )
                controls = {
                    r["scan"]: r[mode]["estimate"] for r in real if r["id"].endswith(":0:0")
                }
                pairs = []
                for r in real:
                    if r["id"].endswith(":0:0"):
                        continue
                    v, base = r[mode]["estimate"], controls[r["scan"]]
                    pairs.append(
                        (
                            v - base - r["shift"] if None not in (v, base) else None,
                            r[mode]["seconds"],
                        )
                    )
                record("Held-out real crops", label, pairs)
        for suffix, group in (
            ("", "Stress suite, detector defects"),
            ("-clean", "Stress suite, clean"),
        ):
            f = D / f"stress-{lib}{suffix}.json"
            if f.exists():
                rows = read(f)
                assert len(rows) == 80
                for mode in ("default",) if lib == "tomojax" else ("default", "wide"):
                    rs = rows if lib == "tomojax" else [r[mode] for r in rows]
                    record(group, f"{name} {mode}", [(r["error"], r["seconds"]) for r in rs])
    with REF.open() as f:
        ref = {r["scan"]: float(r["opposite"]) for r in csv.DictReader(f)}
    diad = defaultdict(list)
    for f in sorted(D.glob("diad-k11-*.json")):
        d = read(f)
        name = d["scan"]
        tp = D / f"diad-tomopy-{name}.json"
        if tp.exists():
            extra = read(tp)
            for k in ("full", "left240", "right240"):
                d[k].update(extra[k])
        for lib, pretty in NAMES.items():
            for mode in ("default",) if lib == "tomojax" else ("default", "wide"):
                key = lib if lib == "tomojax" else f"{lib}_{mode}"
                if key not in d["full"]:
                    continue
                label = f"{pretty} {mode}"
                base = d["full"][key]
                if name in ref:
                    diad["DIAD uncropped vs opposite views", label].append(
                        (base - ref[name], d["full"][key + "_seconds"])
                    )
                for k, shift in (("left240", 120), ("right240", -120)):
                    diad["DIAD cropped", label].append(
                        (d[k][key] - base - shift, d[k][key + "_seconds"])
                    )
    for (group, label), pairs in diad.items():
        record(group, label, pairs)
    (J / "center-summary.json").write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    run()
