"""Recompute the non-rc20 summaries and numerical panels from saved measurements."""

import json
from pathlib import Path
from statistics import median

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path("results")
OUTPUT = ROOT / "supplement"
OUTPUT.mkdir(exist_ok=True)
COLORS = {"tomojax": "#006a9d", "astra": "#c05621", "tigre": "#377d52"}
NAMES = {"tomojax": "TomoJAX", "astra": "ASTRA", "tigre": "TIGRE"}
plt.rcParams.update(
    {"axes.spines.top": False, "axes.spines.right": False, "font.size": 10}
)


def read(name):
    return json.loads((ROOT / name).read_bytes())


def table(columns, rows):
    print("|", " | ".join(columns), "|")
    print("|" + "---|" * len(columns))
    for row in rows:
        print("|", " | ".join(map(str, row)), "|")
    print()


def save(fig, name, alt):
    fig.savefig(OUTPUT / name, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"![{alt}]({name})")


def convergence():
    print("## Backprojector swap and long CGLS runs (rc6)\n")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), layout="constrained")
    rows = read("rc6/walnut-swap.json")["rows"]
    endpoints = {}
    for key in ("tomojax", "astra"):
        points = {r["k"]: r["used"] for r in rows if r["back"] == key}
        endpoints[key] = points[80]
        axes[0].loglog(
            points.keys(), points.values(), ".-", color=COLORS[key], label=NAMES[key]
        )
    print(
        f"With ASTRA forward projection and scoring, the fitted residual at iteration 80 was "
        f"{endpoints['astra']:.4g} with ASTRA backprojection and {endpoints['tomojax']:.4g} "
        f"with TomoJAX ({endpoints['astra'] / endpoints['tomojax']:.3g}×). "
        "This mixed pair does not establish exact transposition.\n"
    )
    axes[0].set(title="Walnut 1 · 51³ · backprojector swap", ylabel="Fitted residual")
    for ax, case, metric, title, ylabel in [
        (axes[1], "sim", "error", "Ellipsoid · 501³", "Relative volume error"),
        (
            axes[2],
            "walnut",
            "tomojax_used",
            "Walnut 1 · 501³",
            "Fitted residual (TomoJAX scorer)",
        ),
    ]:
        curves = read(f"rc6/full-{case}.json")["curves"]
        for lib in COLORS:
            rows = [
                r
                for r in curves[lib + "_cgls"]
                if r["iterations"] >= 10 and "divergence" not in r.get("stdout", "")
            ]
            ax.semilogx(
                [r["iterations"] for r in rows],
                [r[metric] for r in rows],
                ".-",
                color=COLORS[lib],
                label=NAMES[lib],
            )
        ax.set(title=title, ylabel=ylabel)
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.set_xlabel("Iteration budget")
        ax.legend(frameon=False)
    print(
        "The last two panels use each library’s native pair. TIGRE curves end at the last budget before a reported divergence stop. The JSON retains all requested budgets.\n"
    )
    save(
        fig,
        "cgls.png",
        "CGLS residuals for both backprojectors and long native solves on a phantom and Walnut 1",
    )


def geometry():
    print(
        "## Fourier response\n\nThe last entry of each error vector covers the full evaluation region. Edge widths are in pixels.\n"
    )
    d = read("fourier/response.json")
    table(
        ["Method", "Clean relative L2", "Noisy relative L2", "Central / outer edge"],
        [
            [
                name,
                f"{r['clean'][-1]:.2%}",
                f"{r['noisy'][-1]:.2%}",
                " / ".join(f"{x:.2f}" for x in r["edge_width_px"]),
            ]
            for name, r in zip(
                ["Fourier", "FBP", "Fourier with FBP response"],
                (d[k] for k in ("fourier", "fbp", "FBP response")),
                strict=True,
            )
        ],
    )
    print(
        "## Simulated half-acquisition\n\nRelative RMS on a 2,560-column detector with 128 columns of overlap. The wide scan has 5,120 columns. Dashes mark zero reference norm in air.\n"
    )
    d = read("half-acquisition/native-field-errors.json")
    table(
        ["Region", "Half vs truth", "Wide vs truth", "Half vs wide"],
        [
            [
                region,
                *(
                    "—"
                    if d[k][region]["relative_rms"] is None
                    else f"{d[k][region]['relative_rms']:.2%}"
                    for k in ("half_truth", "wide_truth", "half_wide")
                ),
            ]
            for region in d["half_truth"]
        ],
    )
    print(
        "Maximum absolute axis error in pixels. Each noisy setting has three draws.\n"
    )
    errors = {
        (r["overlap"], r["photons"]): max(map(abs, r["errors"]))
        for r in read("half-acquisition/overlap.json")
    }
    table(
        ["Overlap (px)", "Noiseless", "65,535 photons", "8,192 photons"],
        [
            [width, *(f"{errors[width, n]:.3f}" for n in (0, 65535, 8192))]
            for width in sorted({k[0] for k in errors})
        ],
    )
    print(
        "## I13 scan 159815\n\nAgreement with Savu on the saved mask, with Savu as reference. No detector data or reconstructed slices are included.\n"
    )
    table(
        ["Reconstruction", "Relative L2", "Correlation", "RMSE"],
        [
            [
                name,
                f"{r['relative_l2']:.4f}",
                f"{r['correlation']:.4f}",
                f"{r['rmse']:.5g}",
            ]
            for name, r in read("i13/i13-agreement.json")["results"].items()
        ],
    )


def walnuts():
    print("## CWI walnut collection\n")
    records = sorted(
        (r for r in read("walnuts/collection.json") if "error" not in r),
        key=lambda r: r["walnut"],
    )
    ids = [r["walnut"] for r in records]
    assert ids == list(range(1, 43))
    heights = np.array(
        [
            [r["orbit_heights_mm"][k][1:] for r in records]
            for k in ("authors", "tomojax")
        ]
    )
    error = np.abs(heights[0] - heights[1]) / 0.1
    print(
        f"The median absolute height error of the 84 non-anchor orbits is {np.median(error):.2f} voxels at 0.1 mm per voxel. "
        "Two download failures preceded successful retries. All 42 specimens enter the medians, including Walnut 41.\n"
    )
    table(
        ["Orbit", "Median error (voxels)", "Maximum error (voxels)"],
        [[i + 2, f"{median(v):.2f}", f"{max(v):.2f}"] for i, v in enumerate(error.T)],
    )
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for i, c in enumerate(["#006a9d", "#c05621"]):
        left.scatter(*heights[:, :, i], color=c, s=14, label=f"Orbit {i + 2}")
    limits = [heights.min(), heights.max()]
    left.plot(limits, limits, ":", color="0.4")
    left.set(
        xlabel="Calibrated height (mm)",
        ylabel="Fitted height (mm)",
        title="Relative to orbit 1",
    )
    rows = []
    for key, label, c in zip(
        ("original", "aligned", "corrected"),
        ("Original", "Aligned", "Calibrated"),
        ("#555555", "#006a9d", "#c05621"),
        strict=True,
    ):
        values = [r["error_in_walnut"][key] for r in records]
        right.scatter(ids, values, label=label, s=14, alpha=0.8, color=c)
        rows.append([label, f"{median(values):.3f}", f"{values[40]:.3f}"])
    table(["Geometry", "Median relative L2", "Walnut 41"], rows)
    right.set(
        yscale="log",
        xlabel="Walnut",
        ylabel="Relative L2 (log scale)",
        title="Error within the walnut",
    )
    for ax in (left, right):
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
    save(
        fig,
        "walnuts.png",
        "All 42 specimens with fitted heights and reconstruction errors including the Walnut 41 outlier",
    )


def antikythera():
    print("## Antikythera Mechanism Fragment A6\n")
    s = read("antikythera/summary.json")
    slabs = [
        float(line.split()[3])
        for line in (ROOT / "antikythera/slabs.tsv").read_text().splitlines()
        if line.strip()
    ]
    assert len(slabs) == s["native_fdk"]["slab_count"]
    assert abs(sum(slabs) - s["native_fdk"]["summed_section_seconds"]) < 0.02
    fdk = s["native_fdk"]
    cgls = s["survey_cgls_512"]
    pose = s["pose6_alignment"]
    print(
        f"Public laboratory cone-beam scan ({s['source_doi']}, {s['source_license']}) reconstructed on one {s['software']['gpu']} "
        f"with TomoJAX {s['software']['tomojax_version']} ({s['software']['commit']}).\n"
    )
    table(
        ["Check", "Result"],
        [
            [
                "Native 2,048³ out-of-core FDK (16 × 128-slice slabs)",
                f"{sum(slabs):.2f} s ({sum(slabs) / 60:.1f} min); half-scan correlation {fdk['half_scan_correlation_depth_288']:.3f} at depth 288",
            ],
            [
                "512³ CGLS (68 withheld views)",
                f"Rel. L2 {cgls['withheld_relative_l2']['fdk_init']:.4f} -> {cgls['withheld_relative_l2']['cgls_16']:.4f} (16 iters)",
            ],
            [
                "6-DOF alignment (296 withheld views, 20 native sections)",
                f"Edge error improved on {pose['withheld_edge_views_improved_vs_local']}/{pose['withheld_views']} views; alternating-view corr. improved on {pose['native_sections_improved_vs_local']}/{pose['native_sections_checked']} sections",
            ],
        ],
    )


if __name__ == "__main__":
    print("# Additional numerical results\n")
    convergence()
    geometry()
    walnuts()
    antikythera()
