# Measurement provenance

The directory names identify measurement campaigns. A paper about the 1.0 release uses several versions of the software. The timings here do not measure a fresh installation of 1.0.0.

| Evidence | Source and scope |
|---|---|
| [Main comparisons](results/rc20/report.md) | Diamond runs of [4fd1e966c](https://github.com/tristanmanchester/tomojax/commit/4fd1e966c3e345b4d30dc69ed5ae845f93820e29), 8 December 2026 campaign. Original report snapshot `cd941f14fb0bc52d2bd7be6948faf3274f288b77`. The reused K11 preparation record and [earlier axis references](datasets/centers/centers.csv) date to 26 November. |
| [Held-out centre set](datasets/centers/manifest.json) | Frozen 7 December 2026 in source commit `ca056db7b1348fbe618ec272257d4664672a126e` before evaluation. The manifest records rc18 among the generators. The paired evaluation uses rc20. |
| [CGLS stability](results/rc6/) | 26 November campaign on one Blackwell GPU with [rc6](https://github.com/tristanmanchester/tomojax/tree/95118ba625e86704fbee0ccdc4b14a96ff537fbd). Includes the controlled ASTRA-forward swap and the full native solves. |
| [Fourier response](results/fourier/response.json) | 26 November analytic phantom, 2,560 columns, 8,000 views and 50,000 photons. The response implementation is [65667565](https://github.com/tristanmanchester/tomojax/commit/65667565917ed52fc1cdb448df0b8d3ff181705c). |
| [Half-acquisition](results/half-acquisition/) | 27 November simulations. Original field-error record committed in `1aeaabfa92a2de9a55bb30d159db71d22e592d2b`. These records do not identify an exact software revision for each exposure. |
| [CWI walnut collection](results/walnuts/collection.json) | 8 October 2026 laptop campaign. Every fourth view, 2 × 2 binning, one RTX 4070. Preserves both failed download attempts and 42 successful measurements. The collection omits a build identifier. |
| [I13](results/i13/) | The [FBP run](results/i13/i13-fbp-v1-shepp-logan-gpu.json) identifies [f7ca19542](https://github.com/tristanmanchester/tomojax/commit/f7ca19542e5504d0e73b249a53881286045864a0). The [agreement metrics](results/i13/i13-agreement.json) come from the working figure analysis, outside the committed rc20 archive. The file’s SHA-256 is `757b2019181e134a85717f88080f57201adb7ddee6d3e94fed48f7f26f15568b`. |
| [Antikythera A6](results/antikythera/summary.json) | 18–19 December 2026 laptop campaign on one RTX 4070 Laptop GPU with TomoJAX 1.0.0 (`25edfc769`). Public Harvard Dataverse scan (`10.7910/DVN/UCXZWU`, CC BY; X-Tek Systems / Nikon Metrology 2005). Preserves native 2,048³ slab timings (`slabs.tsv`), 512³ CGLS withheld-view scores and 6-DOF pose validation logs (`pose6-stats.log`, `pose6-check.log`). |

## What survives the export

This repository starts with new history. Source archive commit IDs above identify the lab records for provenance. Everything required for CPU replay is here.

- Each allocation, host and GPU gets a consistent label across the records. The same label denotes the same resource. Paths use `$W`, `$NEXUS` and environment aliases. Worker output paths describe the original run. They are not download links.
- The export omits scheduler submissions, neighbouring users, local setup scripts, tracebacks, raw acquisitions, reconstructed slices and individual pixel crops. The launch records preserve timings, memory traces, quality metrics, failures and repeat order. Failure categories come from the original log classifier. The LPRec angle diagnostic is retained verbatim.
- [Initial interrupted runs](results/rc20/comparisons/json/heldout-initial/) stay separate from the [paired reruns](results/rc20/comparisons/json/heldout-paired/). The audit checks all three libraries against the same 240 IDs, their assigned shards, hosts and allocations.
- The original manifest SHA-256 is `6a04b832882482184c28702a85675803b76580a37694808dcec603975f52daa7`. Its generator digest describes the original script. The [exported generator](benchmarks/comparisons/heldout.py) reads input locations from the environment, so its digest differs. CPU replay checks the 120 generated settings against the unchanged [plan](datasets/centers/plan.json).
- The public workers use configurable input paths and interpreters. The [Slurm template](benchmarks/run.slurm) replaces facility-specific launchers. Report generators use the public paths and job labels. [Checksums](SHA256SUMS) cover these versions and the exported evidence.
