"""Generate report.md after the timing, image, reconstruction, pose and center summaries."""

from pathlib import Path
from statistics import median
import json

E = Path(__file__).resolve().parent
J = E / "comparisons/json"


def read(path):
    return json.loads(path.read_text())


def tier(ratio):
    if ratio >= 1.3:
        return "≥1.3× faster"
    if ratio > 1:
        return "faster, <1.3×"
    if ratio == 1:
        return "tie"
    return "slower"


def row(*cells):
    print("| " + " | ".join(map(str, cells)) + " |")


def heading(title, *columns):
    print(f"\n## {title}\n")
    if columns:
        row(*columns)
        row(*["---"] * len(columns))


def t(seconds):
    return f"{seconds:.2f}" if seconds < 100 else f"{seconds:.1f}"


def device(key):
    count, model = key.split("x")
    return count + " " + {"v100s": "V100S", "blackwell": "Blackwell"}[model]


names = {"astra": "ASTRA", "cil": "CIL", "leap": "LEAP", "tigre": "TIGRE", "tomojax": "TomoJAX"}
cases = {
    "cone512": "Cone 512³",
    "cone1024": "Cone 1024³",
    "walnut": "Walnut 1, three orbits",
    "lamino512": "Laminography 512 × 512 × 128",
    "lamino1024": "Laminography 1024 × 1024 × 256",
}
d = read(E / "speed.json")
c = read(J / "summary.json")
center = read(J / "center-summary.json")

print("""# TomoJAX 1.0.0rc20 at Diamond

Release commit `4fd1e966c`. Speed ratios divide the fastest other library’s measured time by the paired TomoJAX time. A ratio above one favors TomoJAX. Reconstruction error, axis error or pose error determines which speed comparisons support a claim at comparable quality. Timing ranges and individual runs accompany the summary.

## Parallel beam on K11 scan 52544

8,000 views, 2,160 detector rows and 2,560 columns at 0.54 µm. Reading the sample counts transfers 88.47 GB for the full scan and 10.49 GB for the central 256 rows. Float32 output occupies 56.62 and 6.71 GB. Timings start at process launch and end at the last durable output. Each job warmed its input files and interleaved three launches of each configuration on an exclusive node. Workers could use 40 CPU cores. The machines had V100S PCIe 32 GB or RTX PRO 6000 Blackwell Server Edition 96 GB cards.

TomoJAX and httomo read the beamline layout directly. ASTRA, CIL, LEAP, Nabu, TIGRE, TomoPy and tomocupy reused a row-chunked copy. The recorded cost to make that copy was 16.2 s reading and 79.8 s writing. Add 96.0 s for a fresh scan, plus 0.1 s for Nabu’s metadata wrapper. These are the preparation records for the reused file from 26 November.

| Region | GPUs | Fastest other (s) | Fastest paired TomoJAX (s) | TomoJAX meeting quality criteria (s) | Other / quality-matched TomoJAX | Result |
|---|---|---|---|---|---:|---|""")
for r in d["comparisons"]:
    n = d["names"]
    ratio = r["matched_ratio"]
    row(
        "Full" if r["region"] == "full" else "256 rows",
        device(r["setup"]),
        f"{n[r['other']]} {t(r['other_s'])}",
        f"{n[r['tomojax']]} {t(r['tomojax_s'])}",
        f"{n[r['matched']]} {t(r['matched_s'])}" if ratio else "—",
        (
            f"{ratio:.2f}× [{min(r['matched_ratios_by_repeat']):.2f}–{max(r['matched_ratios_by_repeat']):.2f}]"
            if ratio
            else "—"
        ),
        tier(ratio) if ratio else "Quality trade-off",
    )

print("""
Brackets show the range of the three within-repeat ratios. The classification uses the ratio of medians. The table takes the fastest complete competing configuration across the all-library job, chunk trials and filter trials, then considers only TomoJAX times from that same job. Both native and row-split modes were timed for multi-GPU TIGRE and LEAP. TomoPy gridrec uses 40 CPU cores. The original, uncalibrated TomoJAX NeXus CLI runs are retained in the raw records. The rankings use the Python worker with detector-axis column 1277.1174, using the same fitted axis as the other libraries. The raw input omits this field and the standalone CLI assumed column 1279.5.

The quality reference is an analytic 32-row phantom with the scan’s width, angles, axis, 20,000-photon noise and disks down to a 3 px radius. Registration accounts for output orientation and pixel-grid origins. A fitted gain accounts for attenuation units. For this comparison, TomoJAX must have relative L2 error and uniform-material noise no more than 2% above the competitor, an edge at least as sharp at the measured 0.25 px sampling, and absolute small-disk contrast error at most 0.02 above the competitor. These descriptive thresholds were applied during analysis. A one-bin loss of measured resolution disqualifies a setting even if it lowers noise. The real scan has no voxel truth. [Full timing ranges, method settings and quality metrics](speed-tables.md) · [Timings and memory per configuration](speed.json)""")
agreement = E / "harness/agreement.json"
if agreement.exists():
    a = read(agreement)
    print("\n### Real-slice agreement\n")
    print(
        "The workers read physical detector row 1080 from the written volumes. The tomocupy worker follows its HDF5 virtual mappings past chunk padding. The httomo worker identifies the row dimension from the output shape. The table shows correlation with calibrated TomoJAX FBP on four held-out 256² patches after fitting a translation on four different patches. The high/low amplitude ratio measures relative response at 0.30–0.48 versus 0.02–0.10 cycles/pixel. Attenuation scale, native-grid correlations, fixed grid corrections and pairwise comparisons are in the records. [All real-slice checks](harness/agreement.json)\n"
    )
    row(
        "Method",
        "Native correlation",
        "Shifted correlation",
        "Fitted Δrow, Δcolumn (px)",
        "High/low amplitude",
    )
    row("---", "---:", "---:", "---", "---:")
    for key in (
        "tomojax-fourier",
        "tomojax-fourier-ramp",
        "tomocupy-fourierrec",
        "tomocupy-linerec",
        "httomo-lprec",
        "httomo-fbp",
        "tomopy-gridrec",
        "astra-fbp",
        "leap-fbp",
    ):
        q = a["patch_response"].get(key)
        if q:
            row(
                d["names"][key],
                q["held_out_native"],
                q["held_out_shifted"],
                ", ".join(map(str, q["shift_yx"])),
                q["high_vs_low_amplitude"],
            )
    pair = a["pair_details"].get("httomo-lprec | tomocupy-fourierrec")
    if pair:
        print(
            f"\nComparing httomo LPRec directly with tomocupy fourierrec gives correlation {pair['corr_shifted_grid']:.5f} after the independently determined grid shifts, and rounds to {pair['corr_shifted_5x5']:.5f} after 5 × 5 averaging."
        )
if (E / "tuning/chunk-agreement.json").exists():
    chunks = read(E / "tuning/chunk-agreement.json")
    key = max(chunks, key=lambda k: chunks[k]["relative_l2"])
    print(
        f"\nAcross {len(chunks)} tuned and baseline slice pairs, the largest relative L2 difference was {chunks[key]['relative_l2']:.3g} ({key}). [Chunk checks](tuning/chunk-agreement.json) · [Filter checks](filters/agreement.json)"
    )

print(
    "\nThe full eight-card httomo LPRec job reported CUFFT_INTERNAL_ERROR in the original configuration. The chunk trial used a 14 GiB memory budget per rank. Some larger tomocupy chunks also exceeded card memory. Tomocupy LPRec rejected the recorded K11 angles. Its uniform-angle check infers 8,110 views from the first 0.022195° step, but the file contains 8,000. We kept the recorded geometry and report no time for this method. The httomo LPRec timings use its own implementation. [Failed launches and successful retries](failed-cases.md)"
)
print("\n### When the fastest method has a different quality profile\n")
print("The Parzen window lowers noise and broadens the edge. For the rows marked as a quality trade-off above, the table below gives the fastest competing configuration for which a TomoJAX run in the same job met all four quality criteria. The fastest overall result stays in the first table.\n")
row("Region", "GPUs", "Fastest comparable other (s)", "Paired TomoJAX (s)", "Other / TomoJAX, repeat range", "Job")
row("---", "---", "---", "---", "---:", "---")
for r in d["comparisons"]:
    peer = r.get("fastest_comparable")
    if peer:
        ratios = peer["ratios_by_repeat"]
        row("Full" if r["region"] == "full" else "256 rows", device(r["setup"]),
            f"{d['names'][peer['other']]} {t(peer['other_s'])}",
            f"{d['names'][peer['tomojax']]} {t(peer['tomojax_s'])}",
            f"{peer['ratio']:.2f}× [{min(ratios):.2f}–{max(ratios):.2f}]", peer["job"])

heading(
    "Cone beam and laminography",
    "Scan",
    "Method, state",
    "TomoJAX (s)",
    "Fastest other (s)",
    "Error, TomoJAX / other or common target",
    "Other / TomoJAX",
    "Result",
)
for key, label in cases.items():
    case = c.get(key, {})
    fd = case.get("fdk", {})
    if "tomojax" in fd:
        tj = fd["tomojax"]
        analytic = "FBP" if key.startswith("lamino") else "FDK"
        for state in ("warm", "cold"):
            others = [
                (v[state], names[n], v["error"])
                for n, v in fd.items()
                if n != "tomojax" and v[state]
            ]
            if not others:
                if state == "warm":
                    row(
                        label,
                        analytic,
                        t(tj[state]),
                        "—",
                        f"{tj['error']:.4f}",
                        "—",
                        "No matched analytic comparator",
                    )
                continue
            seconds, name, err = min(others)
            ratio = seconds / tj[state]
            row(
                label,
                analytic + " " + state,
                t(tj[state]),
                f"{name} {t(seconds)}",
                f"{tj['error']:.4f} / {err:.4f}",
                f"{ratio:.2f}×",
                tier(ratio) if tj["error"] <= err * 1.02 else "Quality trade-off",
            )
    for method, eq in case.get("equal_error", {}).items():
        tj = eq["times"].get("tomojax-")
        others = [v for n, v in eq["times"].items() if n != "tomojax-" and v]
        if not others or not tj:
            continue
        r = min(others, key=lambda x: x["seconds"])
        ratio = r["seconds"] / tj["seconds"]
        censored = any(x["at_first_budget"] for x in others)
        verdict = tier(ratio)
        ratio_text = f"{ratio:.2f}×"
        if censored or tj["at_first_budget"]:
            ratio_text = "—"
            if tj["at_first_budget"] and not censored and ratio > 1:
                ratio_text = f"≥{ratio:.2f}×"
                verdict = "≥1.3× faster" if ratio >= 1.3 else "Faster, upper time bound"
            elif not tj["at_first_budget"] and ratio < 1:
                verdict = "slower"
            else:
                verdict = "Crossing only bounded"
        row(
            label,
            method.upper(),
            ("≤" if tj["at_first_budget"] else "") + t(tj["seconds"]),
            r["label"] + " " + ("≤" if r["at_first_budget"] else "") + t(r["seconds"]),
            f"{eq['target']:.4f}",
            ratio_text,
            verdict,
        )

print("""
One V100S per solve. Input layout preparation and error scoring were outside the timer. FDK includes the first call of each fresh process and subsequent warm calls. The analytic comparison uses a 2% relative-error tolerance. LEAP can have a lower FDK error even where another library finishes first. Relative L2 on the analytic cone and tilted plate is measured inside the field of view. Views come from independent ellipsoid chord integrals, with 2 × 2 subrays, 10,000 incident photons, and a 3³-subsample voxel truth. For the real 501³ walnut the reference is the authors’ all-view AGD reconstruction, scored inside the material mask. The authors used ASTRA in constructing this reference, which can favor its discretization. All three source heights are retained. The known-vector multi-orbit geometry supports fewer FDK implementations. ASTRA supplies a matching forward/backprojector for the tilted geometry and has no corresponding analytic laminography FBP.

For CGLS and SIRT we measure both fixed iteration budgets and the time to a common error. Each budget starts from zero after a one-iteration warm-up. For each library, take the lowest measured error over all of its settings. The common target is the largest of those minima. Times between measured budgets are interpolations in log error and elapsed seconds. A crossing at the first measured budget above one iteration gives only an upper bound. Reconstructions on the convergence curves used one solve per point. Peak device memory is sampled in a separate process every 10 ms and includes the library’s CUDA context. The detailed tables also show the tightest error reached by TomoJAX and any competitor, the number of timing repeats, each library’s lowest sampled error, default-stop results, forward checks and signed adjoint probes. [Time, memory and error tables](comparison-tables.md) · [Convergence figures](figures/)

SIRT uses a nonnegative volume. ASTRA’s Relaxation, TIGRE’s lmbda and CIL’s relaxation were tested both at their default of 1 and at 1.75, TomoJAX’s plain-SIRT default. LEAP uses fixed relaxation 0.9. Explicit iteration budgets and default stopping are scored separately.""")

print("\n### Default stopping on the noisy cone scans\n")
for key in ("cone512", "cone1024"):
    record = c[key]
    result = record.get("tomojax_default", {}).get("cgls")
    fixed = J / key / "tomojax-cgls-r1.json"
    if result and fixed.is_file():
        baseline = read(fixed)["rows"][0]
        print(f"On {cases[key]}, TomoJAX’s held-out prediction rule stopped CGLS after {result['iterations']:.0f} iterations with {result['error']:.5f} relative error. The fixed 20-iteration solve gave {baseline['error_fov']:.5f}.\n")
large = c["cone1024"].get("tomojax_default", {}).get("sirt")
fixed = J / "cone1024/tomojax-sirt-r1.json"
if large and fixed.is_file():
    plain = read(fixed)["rows"][0]
    print(f"Plain SIRT completed 50 iterations on a single 32 GiB V100S in {plain['seconds']:.1f} s with {plain['error_fov']:.5f} relative error. The default accelerated SIRT stopped after {large['iterations']:.0f} iterations at {large['error']:.5f} in {large['seconds']:.1f} s cold. The previous release measurements reported an allocation failure on the plain solve and late default CGLS stops on both cone scans.")

print("\n### Where another reconstruction has lower error\n")
print(
    "This table lists tested configurations where another library’s minimum relative error is more than 2% below TomoJAX’s on the same scan and method. The minima for the iterative methods are over the sampled from-zero convergence budgets. Default-stop outcomes are listed separately in the detailed tables.\n"
)
row("Scan", "Method", "TomoJAX error", "Lowest competing error", "Competing library or setting")
row("---", "---", "---:", "---:", "---")
for key, label in cases.items():
    record = c.get(key, {})
    fd = record.get("fdk", {})
    peers = [(r["error"], names[lib]) for lib, r in fd.items() if lib != "tomojax"]
    if peers and "tomojax" in fd:
        other, name = min(peers)
        ours = fd["tomojax"]["error"]
        if other < 0.98 * ours:
            row(label, "FDK", f"{ours:.4f}", f"{other:.4f}", name)
    for method in ("cgls", "sirt"):
        rows = record.get(method, {})
        ownkey = "tomojax-" if method == "sirt" else "tomojax"
        best = rows.get(ownkey, {}).get("best")
        peers = [
            (r["best"]["error"], r.get("label", names.get(lib, lib)))
            for lib, r in rows.items()
            if lib != ownkey and r.get("best")
        ]
        if best and peers:
            other, name = min(peers)
            if other < 0.98 * best["error"]:
                row(label, method.upper(), f"{best['error']:.4f}", f"{other:.4f}", name)

heading(
    "TV regularization",
    "Scan",
    "TomoJAX auto weight, 100 iterations (error)",
    "Best factor, error",
    "Default stop, iterations and error",
    "External comparison",
)
for key in ("par512", "lamino512", "cone512", "walnut-sparse20"):
    q = c["tv"].get(key)
    if not q or len(q["errors"]) != 7:
        continue
    factor = q["best_factor"]
    best = q["errors"][str(factor)][0]
    default = q["default"]
    row(
        key,
        f"{q['auto']:.3g}, {q['errors']['1.0'][0]:.4f}",
        f"{factor:g}×, {best:.4f}",
        f"{default['effective_iterations']}, {default.get('error_walnut', default.get('error_fov')):.4f}"
        if default
        else "—",
        "TIGRE and CIL, equal-error row above" if key == "cone512" else "TomoJAX weight sweep only",
    )
print(
    "\nEach weight is expressed in the library’s own objective units. The cone weight sweeps give CIL 50 iterations and TIGRE and TomoJAX 100. Separate runs at multiple budgets compare time at equal error. CIL’s GPU TV plugin requires glibc 2.29. The installed Diamond module used its GPU projector and CPU TV proximal step. [Weight and iteration sweeps](comparison-tables.md)"
)

heading(
    "Rotation center",
    "Case",
    "TomoJAX default (s)",
    "Fastest other (s)",
    "Within 1 px, TomoJAX / other",
    "Median error (px), TomoJAX / other",
    "Other / TomoJAX",
    "Result",
)
for group, modes in center.items():
    tj = modes.get("TomoJAX default")
    others = [(v["seconds"], n, v) for n, v in modes.items() if not n.startswith("TomoJAX")]
    if not tj or not others:
        continue
    sec, n, r = min(others)
    ratio = sec / tj["seconds"]
    ok = tj["within1"] >= r["within1"] and tj["median_px"] <= r["median_px"] + 0.05
    row(
        group,
        t(tj["seconds"]),
        n + " " + t(sec),
        f"{tj['within1']} / {r['within1']} of {tj['n']}",
        f"{tj['median_px']:.3f} / {r['median_px']:.3f}",
        f"{ratio:.2f}×",
        tier(ratio) if ok else "Quality trade-off",
    )
print("""
Center times exclude projection loading. On the frozen set, TomoJAX used the direct and joint fits. Algotom and TomoPy used their default Vo search and half-widths of 0.46 and 0.30 times the detector width. The 0.30 choice came after the original study. Each case evaluated all three libraries on the same node in one job. Three partial shards and the first stress/DIAD job were rerun after TomoPy’s multiprocessing manager exceeded the Unix socket path limit. The launcher used a shorter path to the same scratch directory. A later shard reached its eight-hour limit after 28 of 30 complete comparisons. Its two remaining cases (`k11-52625:284:103` and `aps-2bm:0:0`) repeated all three libraries in job job-023. [Receipts at the time limit](comparisons/json/heldout-initial/). The clean-render controls also test narrower, wider and truth-centered search windows. The held-out trials gave each Vo implementation all ten cores and also timed Algotom with four and TomoPy with two, as in the original comparison. Synthetic error is against the planted axis. The 96 held-out crop errors are differences from each method’s own uncropped estimate. This tests shift consistency. Opposite views provide an independent reference for the 22 DIAD bands. The timing classification requires at least as many results within one pixel and a median error no more than 0.05 px larger. Individual searches, worst errors, failures and subsets within each default search window are reported separately. [Held-out results](heldout.md) · [Stress and DIAD results](center.md) · [Paired center job and 51 command exits](jobs/center-pair.json) · [Frozen manifest](../../datasets/centers/manifest.json)""")
if "Held-out synthetic scans" in center:
    synthetic = center["Held-out synthetic scans"]
    crops = center["Held-out real crops"]
    trial = next((r, p) for p in (J / "heldout-paired").glob("tomojax-s*.json") for r in read(p) if r["id"] == "analytic-09")
    case, file = trial
    print(f"\nThe direct center fit was within 1 px on {synthetic['TomoJAX default']['within1']}/120 synthetic scans and {crops['TomoJAX default']['within1']}/96 real crops. The joint fit reached {synthetic['TomoJAX joint']['within1']}/120 and {crops['TomoJAX joint']['within1']}/96. On `analytic-09`, with planted displacement {case['truth']:.3f} px, the direct fit returned {case['default']['estimate']:.3f} px and the joint fit {case['joint']['estimate']:.3f} px. To reproduce, run `heldout_run.py tomojax {file.stem.split('-s')[1]}/8` with an empty result directory and compare the two fits for `analytic-09`. [Recorded fits]({file.relative_to(E)})")
i13 = J / "centre/i13-full-height.json"
if i13.exists():
    z = read(i13)["full_height"]
    print(
        f"\nOn I13 159815, the full-height fit (detector rows 300–1860, binned by eight vertically) gave {z['estimate']:+.3f} px in {t(z['seconds_first'])} s cold and {t(z['seconds_second'])} s warm. Savu records +120.0 px, a difference of {z['estimate'] - 120:+.3f} px. The previous measurement reported a fit about 3 px from Savu. The Vo measurements use separate narrow bands. [Full-height fit and opposed pairs](comparisons/json/centre/i13-full-height.json)"
    )

heading("Alignment and automatic differentiation")
print(
    (E / "pose-and-torch.md")
    .read_text()
    .replace("## Alignment", "### Pose recovery", 1)
    .replace("## PyTorch bridge", "### PyTorch bridge")
    .rstrip()
)
p = J / "align-paired/tomopy-720-256-256.json"
if p.exists():
    scores = read(J / "align-paired/score-720-256-256.json")
    methods = read(p)
    times = {
        m: median(r["seconds"] for r in methods if r["run"] == m)
        for m in {r["run"] for r in methods}
    }
    if all(m in scores for m in times):
        tm = read(J / "align-paired/tomojax-720-256-256.json")
        fast = min(times, key=times.get)
        ours = median(r["seconds"] for r in tm if not r["cold"])
        err = min(scores[fast][0], scores[fast + "-flipped"][0])
        ratio = times[fast] / ours
        print(
            f"\nOn the translation twin the fastest other method was TomoPy {fast}, {t(times[fast])} s and {err:.3f} px RMS, against TomoJAX’s {t(ours)} s warm and {tm[0]['landmark_rms_px']:.3f} px RMS ({ratio:.2f}×)."
        )
print("""
On the parallel and cone pose twins, rc20 reduced landmark RMS to 0.375 and 0.313 px, respectively, compared with 1.56 and 1.22 px in the earlier rc18 comparison. The native rotation/tilt fits, ruby track and orbit heights have accuracy references but no timed external fitter for the same pose model. The six autograd cases compare PyTorch and JAX calls into the same TomoJAX projection kernels. The JAX autodiff path is faster on both parallel and both laminography sizes. The PyTorch path is faster on the two cone sizes, by less than 1.3×. These rows measure framework overhead.

## Reproduction

The parallel-beam job records retain the pseudonymous job and node labels, repeat order, device count, library versions, input warm-up, worker routes and memory. The rc20 wheel SHA-256 was `a81c7087de49e071af43d4de4331b6998295f7d79ad383a6ee316b2098095977`. Tomocupy 1.1.0 was rebuilt for sm_70 and sm_120. The comparison workers use ASTRA 2.5.0, TIGRE 3.3.1, LEAP 63c9544, CIL 26.0.0, Algotom 1.7.0 and TomoPy 1.15.3. The parallel-beam jobs also tested httomo 3.3.2 with httomolibgpu 6.0.1 and Nabu 2026.1.3. CIL’s cone backend comes from its own module. The frozen held-out manifest SHA-256 was `6a04b832882482184c28702a85675803b76580a37694808dcec603975f52daa7`. [Worker sources](../../benchmarks/k11/) · [Environments](../../environments/) · [Comparison workers](../../benchmarks/comparisons/) · [Iteration plans](comparisons/scripts/)

To regenerate the tables, run the following in this directory with NumPy and Matplotlib installed. Figures use the noninteractive backend.

```sh
python summarize.py > speed-tables.md
python failure_table.py > failed-cases.md
python comparisons/scripts/report20.py comparisons/json figures > comparison-tables.md
python comparisons/scripts/center_summary.py
python comparisons/scripts/centre_report.py comparisons/json ../../datasets/centers/centers.csv figures/center.png > center.md
python comparisons/scripts/heldout_report.py comparisons/json ../../datasets/centers/manifest.json figures/heldout.png > heldout.md
python comparisons/scripts/translation_summary.py
python comparisons/scripts/pose_and_torch.py > pose-and-torch.md
python write_report.py > report.md
python check_results.py
```""")
