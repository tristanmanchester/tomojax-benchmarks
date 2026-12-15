"""Full-volume reconstruction times for Diamond K11 scan 52544.

    python figures/speed.py results/rc20/speed.json results/rc20/figures/speed-comparison.png

Each point is the median of three fresh launches with 40 CPU cores on the same
node shared with a TomoJAX configuration in its trial. Times include the final flush. Libraries
using a row-chunked copy needed 96.0 s of one-time input preparation. The
calibrated TomoJAX runs used a NumPy output memmap. Source: the rc20 evidence
repository, results/rc20. The chart takes the fastest complete
configuration of each method and shows the range of its three launches.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import json
from typing import Any
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator

PANELS = (
    "1 \u00d7 Tesla V100S",
    "4 \u00d7 Tesla V100S",
    "1 \u00d7 RTX PRO 6000\nBlackwell",
    "8 \u00d7 RTX PRO 6000\nBlackwell",
)
BLUE, GRAY = "#2a78d6", "#52514e"


def style() -> None:
    """Matplotlib settings shared by the figures."""
    mpl.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 150,
            "font.size": 9,
            "axes.titlesize": 9,
            "axes.titlepad": 4,
            "image.cmap": "gray",
            "image.interpolation": "nearest",
        }
    )


def save(fig: Any, path: Path, *, palette: bool = True) -> None:
    """Write ``fig`` to ``path`` and close it: a 256-color PNG unless ``palette`` is False."""
    from PIL import Image

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.04, facecolor="white")
    plt.close(fig)
    if palette:  # gray figures fit 256 colors; one with color gradients does not
        with Image.open(path) as image:
            quantized = image.convert("RGB").quantize(256)
        quantized.save(path, optimize=True)
    print(f"wrote {path}")


def series(data, keys):
    labels = {
        "tomojax-fourier-shepp-logan": "TomoJAX Shepp-Logan",
        "tomocupy-fourierrec-parzen": "tomocupy Parzen",
        "tomopy-gridrec": "TomoPy gridrec (CPU)",
    }
    times, quality = {}, {}
    for key in keys:
        label = labels.get(key, data["names"][key])
        q = data["quality"][key]
        quality[label] = q["rel_l2"], q["edge_10_90_px"]
        times[label] = []
        for setup in data["setups"]:
            runs = [
                s["full"][setup][key]
                for s in data["series"].values()
                if key in s["full"][setup]
            ]
            if key == "tomopy-gridrec" and not setup.startswith("1x"):
                times[label].append(None)
                continue
            best = min(runs, key=lambda r: r["median"])
            lo, mid, hi = sorted(best["seconds"])
            times[label].append((lo, mid, hi))
    return times, quality


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("speed", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = json.loads(args.speed.read_bytes())
    FOURIER, quality = series(
        data,
        [
            "tomojax-fourier",
            "tomojax-fourier-ramp",
            "tomojax-fourier-shepp-logan",
            "tomocupy-fourierrec",
            "tomocupy-fourierrec-parzen",
            "httomo-lprec",
            "tomopy-gridrec",
        ],
    )
    FBP, quality_fbp = series(
        data,
        [
            "tomojax-fbp",
            "tomocupy-linerec",
            "tigre-fbp",
            "nabu-fbp",
            "nabu-hbp",
            "astra-fbp",
            "leap-fbp",
            "httomo-fbp",
            "cil-fbp",
        ],
    )
    QUALITY = quality | quality_fbp
    style()
    fig, axes = plt.subplots(2, 2, figsize=(8.4, 10.1), sharey=True)
    fig.subplots_adjust(
        left=0.46, right=0.997, bottom=0.055, top=0.83, wspace=0.14, hspace=0.29
    )
    fig.text(
        0.006, 0.98, "Diamond K11 scan 52544 · rc20", va="top", size=14, weight="bold"
    )
    fig.text(
        0.006,
        0.943,
        "Full volume · 2160 \u00d7 2560 \u00d7 2560 voxels",
        va="top",
        size=11,
    )
    fig.text(
        0.006,
        0.913,
        "Elapsed seconds on K11 · relative L2 and edge width on a matched phantom",
        va="top",
        size=11,
    )
    fig.text(
        0.006,
        0.882,
        "Best settings per method · range of three launches · row-chunked inputs add 96 s once",
        va="top",
        color=GRAY,
    )

    for index, (title, ax) in enumerate(zip(PANELS, axes.flat, strict=True)):
        ax.set_title(title, weight="bold", fontsize=10)
        ax.set_xscale("log")
        ax.set_xlim(15, 1750)
        ax.set_xticks([30, 100, 300, 1000], ["30", "100", "300", "1000"])
        ax.xaxis.set_minor_locator(NullLocator())
        ax.spines[["left", "right", "top"]].set_visible(False)
        ax.tick_params(axis="both", length=0, pad=3)
        ax.grid(axis="x", color="0.9", lw=0.7)
        ax.set_axisbelow(True)
        ax.set_ylim(len(FOURIER) + len(FBP) + 0.7, -1.5)
        ax.set_yticks([])
        y = -1
        for family, methods in (
            ("Fourier-type", FOURIER),
            ("Filtered backprojection", FBP),
        ):
            if index % 2 == 0:
                ax.text(
                    -0.65,
                    y,
                    family,
                    transform=ax.get_yaxis_transform(),
                    ha="right",
                    va="center",
                    fontsize=9,
                    weight="bold",
                )
                if family == "Fourier-type":
                    for x, label in ((-0.37, "Rel. L2"), (-0.04, "Edge (px)")):
                        ax.text(
                            x,
                            y,
                            label,
                            transform=ax.get_yaxis_transform(),
                            ha="right",
                            va="center",
                            size=8,
                        )
            ax.axhline(y, color="0.77", lw=0.75)
            for method, measurements in methods.items():
                y += 1
                color = BLUE if method.startswith("TomoJAX") else GRAY
                if index % 2 == 0:
                    ax.text(
                        -0.65,
                        y,
                        method,
                        transform=ax.get_yaxis_transform(),
                        ha="right",
                        va="center",
                        fontsize=10,
                        color=color,
                    )
                    if method in QUALITY:
                        error, edge = QUALITY[method]
                        for x, label in (
                            (-0.37, f"{error:.3f}"),
                            (-0.04, f"{edge:.2f}"),
                        ):
                            ax.text(
                                x,
                                y,
                                label,
                                transform=ax.get_yaxis_transform(),
                                ha="right",
                                va="center",
                                size=9,
                            )
                cell = measurements[index]
                if cell is None:
                    continue
                low, median, high = cell
                ax.plot([low, high], [y, y], color=color, lw=1.4, marker="|", ms=5)
                ax.plot(median, y, marker="o", ms=3.4, color=color)
                # Keep labels inside narrow panels at both ends of the time axis.
                left = median > 300
                ax.annotate(
                    f"{median:#.4g}".rstrip("."),  # four significant figures
                    (low if left else high, y),
                    xytext=(-4 if left else 4, 0),
                    textcoords="offset points",
                    ha="right" if left else "left",
                    va="center",
                    color=color,
                    fontsize=10,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.1},
                )
            y += 1.3
    fig.supxlabel("Elapsed time (s, log scale)", x=0.65, y=0.002, fontsize=10)
    save(fig, args.output, palette=False)


if __name__ == "__main__":
    main()
