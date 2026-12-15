# Find a result from the paper

Use the section names if figure numbering changes. The CPU replay produces the numerical tables and plots below. It does not typeset the manuscript, render interface screenshots or reconstruct private scans.

| Paper topic | Saved measurements and outputs |
|---|---|
| Overview, figure 1 | [Headline comparisons and conditions](../results/rc20/report.md). The schematic is a manuscript asset. |
| Adjoint mismatch, table 1 | [Per-probe records](../results/rc20/comparisons/json/) under each geometry’s `*-adjoint.json`. [Comparison tables](../results/rc20/comparison-tables.md) report the positive and signed probes. |
| CGLS stability, figure 2 | [Controlled swap and long runs](../results/rc6/) → [three numerical panels](../results/supplement/cgls.png). |
| K11, figure 3 and table 2 | [Per-configuration medians, repeats and quality](../results/rc20/speed.json) → [timing figure](../results/rc20/figures/speed-comparison.png), [speed tables](../results/rc20/speed-tables.md) and [failure table](../results/rc20/failed-cases.md). |
| Fourier response, table 3 | [Analytic disk metrics](../results/fourier/response.json) → [clean and noisy errors](../results/supplement/README.md#fourier-response). |
| Cone beam and laminography, figure 4 and table 4 | [Solver records](../results/rc20/comparisons/json/) → [first and repeat FDK calls, equal-error times and TV sweeps](../results/rc20/comparison-tables.md) and [individual curves](../results/rc20/figures/). |
| Centre finding, table 5 | [Held-out breakdowns](../results/rc20/heldout.md), [controls](../results/rc20/center.md), [held-out figure](../results/rc20/figures/heldout.png) and [centre errors](../results/rc20/figures/center.png). |
| Real scans and few-view recovery, figures 5 and 6 | [Acquisition drivers](../benchmarks/real/) and [I13 agreement](../results/i13/i13-agreement.json). Rebuilding the scan panels requires the source volumes. |
| Alignment, figure 7 and table 6 | [Walnut collection](../results/walnuts/collection.json) → [42-specimen plot](../results/supplement/walnuts.png). [Pose and translation scores](../results/rc20/pose-and-torch.md) use the rc20 fits. The ruby and TEM image panels require beamline data. |
| Studio and MCP, figure 8 | [Studio verification](https://github.com/tristanmanchester/tomojax/blob/v1.0.0/studio/README.md#verification) covers interface captures. |
| Supplementary half-acquisition tables | [Simulated records](../results/half-acquisition/) → [radial regions and overlap](../results/supplement/README.md#simulated-half-acquisition). |
| Supplementary autograd, alignment and verification | [Framework and pose timings](../results/rc20/pose-and-torch.md). [Lean and Z3 checks](https://github.com/tristanmanchester/tomojax/blob/v1.0.0/formal/README.md) run in the software repository. |

[Build order](../reproduce/build.sh) · [K11 plot source](speed.py) · [Additional numerical panels](companion.py) · [Convergence analysis](../results/rc20/comparisons/scripts/report20.py)
