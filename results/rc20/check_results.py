"""Audit measurement coverage and pairing against the submitted benchmark plans.

Print any missing planned rows (including partially completed iteration/weight
sweeps) and failures. Exit nonzero on missing required rows, a bad pair or
nonstandard JSON. No Slurm access or raw scan arrays are needed.
"""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import shlex
import sys

E = Path(__file__).resolve().parent
S = E / "comparisons/scripts"
J = E / "comparisons/json"
LIBS = {"tomojax", "astra", "tigre", "leap", "cil"}


def reject(x):
    raise ValueError(f"nonfinite JSON value {x}")


def read(path):
    return json.loads(path.read_text(), parse_constant=reject)


def expected(plan_name, line):
    fields = shlex.split(line)
    if not fields or fields[0] not in LIBS:
        return
    lib, case, method = fields[:3]
    options = dict(zip(fields[3::2], fields[4::2], strict=True))
    relax = options.get("--relax")
    tag = options.get("--tag")
    name = "-".join(filter(None, [lib, method, (f"relax{float(relax):g}" if relax else ""), tag]))
    file = J / case / (name + ".json")
    if not file.exists():
        return f"{plan_name}: missing {file.relative_to(J)}"
    d = read(file)
    reps = int(options.get("--repeats", "1"))
    rows = d["rows"]
    if method == "check":
        want = 1
        got = int("fp_vs_exact" in d)
    elif method == "adjoint":
        want = 4
        got = len(rows)
    elif method == "fdk":
        want = reps + 1
        got = len(rows)
    elif method == "default":
        want = (reps + 1) * len(options.get("--methods", "cgls,sirt,fista").split(","))
        got = len(rows)
    else:
        budgets = list(map(int, options["--budgets"].split(",")))
        weights = options.get("--weights", "auto").split(",")
        want = reps * len(budgets) * len(weights)
        got = len(rows)
        if sorted({r["iterations"] for r in rows}) != sorted(budgets):
            return f"{plan_name}: missing iteration budgets for {file.relative_to(J)}"
    if got != want:
        return f"{plan_name}: {file.relative_to(J)} has {got} rows, expected {want}"


def run():
    base = defaultdict(list)
    problems = []
    for p in E.rglob("*.json"):
        try:
            d = read(p)
        except ValueError as exc:
            problems.append(f"{p.relative_to(E)}: {exc}")
            continue
        if not isinstance(d, dict):
            continue
        k = d.get("case")
        if isinstance(k, dict) and d.get("status") == "ok":
            if (
                k["library"].startswith("tomojax")
                and d.get("versions", {}).get("tomojax") != "1.0.0rc20"
            ):
                problems.append(f"Wrong package version: {p.relative_to(E)}")
            if k["region"] in ("band256", "full"):
                base[(d["slurm_job"], k["region"], k["gpu_model"], k["gpus"], d["rep"])].append(
                    k["library"]
                )
        elif d.get("library") == "tomojax" and "version" in d and d["version"] != "1.0.0rc20":
            problems.append(f"Wrong solver version: {p.relative_to(E)}")
    for p in sorted(S.glob("plan-*.txt")):
        for line in p.read_text().splitlines():
            item = expected(p.name, line)
            if item:
                problems.append(item)
    speed = read(E / "speed.json")
    for region in ("full", "band256"):
        for setup in speed["setups"]:
            expected_keys = set(speed["names"])
            if not setup.startswith("1x"):
                expected_keys.remove("tomopy-gridrec")
            records = [coll[region][setup] for coll in speed["series"].values()]
            available = {k for group in records for k in group}
            for k in sorted(expected_keys - available):
                if k == "tomocupy-lprec":
                    case = f"k11-52544-{region}-tomocupy-lprec-pipeline-{setup}"
                    refusal = "lprec method works only with equally spaced angles in the interval [0,180) deg."
                    failed = E / "filters" / case / "rep1.failed.json"
                    if failed.exists():
                        receipt = read(failed)
                        if receipt["case"]["id"] == case and refusal in "\n".join(receipt["log_tails"]):
                            continue
                problems.append(f"Missing three completed launches of {k} on {region} {setup}")
            if not setup.startswith("1x"):
                for key in ("leap-fbp", "tigre-fbp"):
                    modes = {
                        m["route"] for group in records if key in group for m in group[key]["modes"]
                    }
                    if not {"native", "row split"} <= modes:
                        problems.append(f"Missing multi-GPU route for {key} {region} {setup}")
            for key in ("tomocupy-fourierrec", "tomocupy-linerec"):
                modes = {
                    m["route"] for group in records if key in group for m in group[key]["modes"]
                }
                required = {"chunk 8", "chunk 16"}
                if setup.endswith("blackwell"):
                    required.add("chunk 32")
                if not required <= modes:
                    problems.append(
                        f"Missing feasible chunks {required - modes} for {key} {region} {setup}"
                    )
    for r in speed["comparisons"]:
        count, model = r["setup"].split("x")
        for rep in (1, 2, 3):
            libs = base[(r["job"], r["region"], model, int(count), rep)]
            if "tomojax" not in libs:
                problems.append(f"Missing paired TomoJAX {r['job']} rep {rep}")
            if r["other"].split("-")[0] not in libs and r["other"] != "tomopy-gridrec":
                problems.append(f"Missing paired competitor {r['job']} rep {rep}")
        if r["matched_ratio"] and not r["matched_ratios_by_repeat"]:
            problems.append(f"Missing repeat ratios {r['job']}")
    if len(speed["comparisons"]) != 8:
        problems.append("Missing parallel-beam comparisons")
    for f in (
        "harness/agreement.json",
        "harness/quality.json",
        "tuning/chunk-agreement.json",
        "filters/quality.json",
        "filters/agreement.json",
        "figures/heldout.png",
        "figures/center.png",
        "comparisons/json/centre/i13-full-height.json",
    ):
        if not (E / f).is_file():
            problems.append("Missing " + f)
    for k in ("tomojax", "cil", "tigre"):
        f = J / "cone512" / f"{k}-fista-curve.json"
        if not f.exists() or len(read(f)["rows"]) != (5 if k == "cil" else 6):
            problems.append(f"Missing FISTA curve {k}")
    for lib in ("tomojax", "algotom", "tomopy"):
        all_ids = []
        for f in (J / "heldout-clean").glob(f"{lib}-s*.json"):
            rows = read(f)
            all_ids.extend(r["id"] for r in rows)
        if len(all_ids) != 120 or len(set(all_ids)) != 120:
            problems.append("Clean set incomplete for " + lib)
    for lib in ("tomojax", "algotom", "tomopy"):
        for suffix in ("", "-clean"):
            path = J / "centre" / f"stress-{lib}{suffix}.json"
            if not path.exists() or len(read(path)) != 80:
                problems.append(f"Missing stress results {path.name}")
    for lib in ("", "tomopy-"):
        diad = list((J / "centre").glob(f"diad-{lib}k11-*.json"))
        if len(diad) != 22 or any(not {"full", "left240", "right240"} <= set(read(path)) for path in diad):
            problems.append(f"Incomplete paired DIAD runs for {lib or 'tomojax/algotom'}")
    for lib in ("algotom", "tomopy"):
        for stem in ("centred", "range"):
            f = J / "heldout-clean" / f"{stem}-{lib}.json"
            if not f.exists() or not read(f):
                problems.append("Missing clean control " + f.name)
    if not (J / "align-paired/score-720-256-256.json").exists():
        problems.append("Missing paired translation scores")
    m = E.parents[1] / "datasets/centers/manifest.json"
    assert (
        hashlib.sha256(m.read_bytes()).hexdigest()
        == "6a04b832882482184c28702a85675803b76580a37694808dcec603975f52daa7"
    )
    manifest = read(m)
    expected_ids = [r["id"] for r in manifest["scans"]]
    expected_ids += [
        f"{r['id']}:{left}:{right}" for r in manifest["real"] for left, right in r["crops"]
    ]
    ids_by_shard = {}
    for i in range(8):
        files = [
            J / "heldout-paired" / f"{lib}-s{i}.json" for lib in ("tomojax", "algotom", "tomopy")
        ]
        if not all(p.is_file() for p in files):
            problems.append(f"Missing paired held-out shard {i}")
            continue
        pools = [read(p) for p in files]
        ids = {r["id"] for r in pools[0]}
        for rows in pools:
            for record in rows:
                for key, value in record.items():
                    if key.endswith("_failure") and ("EOFError" in value or "AF_UNIX" in value):
                        problems.append(f"Infrastructure failure in shard {i}, {record['id']}, {key}: {value}")
            if len(rows) != 30 or {r["id"] for r in rows} != ids:
                problems.append(f"Held-out coverage, shard {i}")
        by_id = [{r["id"]: r for r in rows} for rows in pools]
        for trial in set.intersection(*(set(index) for index in by_id)):
            pairs = {(index[trial].get("job"), index[trial].get("node")) for index in by_id}
            if len(pairs) != 1 or any(job is None or node is None for job, node in pairs):
                problems.append(f"Unpaired held-out case {trial}: {pairs}")
        if ids != set(expected_ids[i::8]):
            problems.append(f"Held-out IDs differ from the frozen manifest in shard {i}")
        ids_by_shard[i] = ids
    if sum(len(ids) for ids in ids_by_shard.values()) != 240:
        problems.append("Held-out coverage below 240")
    # Every solver's crossing of a target is from a curve on the same host/job as TomoJAX.
    s = read(J / "summary.json")
    for case, results in s.items():
        for method, eq in results.get("equal_error", {}).items():
            jobs = set()
            for variant in eq["times"]:
                lib, relax = variant.split("-", 1)
                file = J / case / ("-".join(filter(None, [lib, method, relax, "curve"])) + ".json")
                rec = read(file)
                jobs.add((rec["job"], rec["host"]))
            if len(jobs) != 1:
                problems.append(f"Unpaired convergence data {case} {method}: {jobs}")
    problems = sorted(set(problems))
    for line in problems:
        print(line)
    print(f"{len(problems)} coverage or pairing issues")
    return bool(problems)


if __name__ == "__main__":
    sys.exit(run())
