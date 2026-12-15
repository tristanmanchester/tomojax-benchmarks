"""Analytic disk-chord benchmark. Pixel/detector pitch is one length unit."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("XLA_PYTHON_CLIENT_ALLOCATOR", "platform")
import tomojax as tj
from tomojax.recon import FourierConfig

p = argparse.ArgumentParser()
p.add_argument("output", type=Path)
p.add_argument("--texture", action="store_true")
p.add_argument("--photons", type=int, default=50000)
p.add_argument("--seed", type=int, default=851)
p.add_argument("--size", type=int, default=256)
p.add_argument("--views", type=int, default=800)
args = p.parse_args()
n, views = args.size, args.views
u = np.arange(n) - (n - 1) / 2
y, x = np.meshgrid(u, u, indexing="ij")
angles = np.arange(views) * (180 / views)
theta = np.deg2rad(angles)[:, None]
disks = [
    (0, 0, 0.47 * n, 1 / n),
    (0, 0, 0.075 * n, 0.7 / n),
    (0.34 * n, 0.11 * n, 0.075 * n, 0.7 / n),
    (-0.24 * n, -0.20 * n, 0.095 * n, -0.65 / n),
]
for i in range(9):
    disks.append(((-0.21 + 0.05 * i) * n, 0.24 * n, 1 + i * 0.12, 1 / n))

truth = np.zeros((n, n))
sino = np.zeros((views, n))
# Area averages for the output voxels. Integrate chord lengths over each bin
# using their closed-form primitive, including both support endpoints.
for cx, cy, r, mu in disks:
    d = u - (cx * np.cos(theta) - cy * np.sin(theta))

    def primitive(t):
        t = np.clip(t, -r, r)
        return t * np.sqrt(np.maximum(0, r * r - t * t)) + r * r * np.arcsin(t / r)

    sino += mu * (primitive(d + 0.5) - primitive(d - 0.5))
    radius_map = np.hypot(x - cx, y - cy)
    truth[radius_map <= r - 1] += mu
    band = abs(radius_map - r) < 1
    bx, by = x[band] - cx, y[band] - cy
    coverage = np.zeros(bx.size)
    for dx in (np.arange(64) + 0.5) / 64 - 0.5:
        h = np.sqrt(np.maximum(0, r * r - (bx + dx) ** 2))
        coverage += np.maximum(0, np.minimum(by + 0.5, h) - np.maximum(by - 0.5, -h)) / 64
    truth[band] += mu * coverage

if args.texture:
    # Add distributed, rotated anisotropic Gaussian inclusions at different scales.
    # Both detector-bin averages and line integrals follow the continuous Radon transform.
    from scipy.special import ndtr

    for k in range(24):
        angle = k * 2.39996323
        centre = 0.41 * n * np.sqrt((k + 0.5) / 24)
        cx, cy = centre * np.cos(angle), centre * np.sin(angle)
        phi = 1.7 * k
        sx, sy = 1.1 * (1 + k % 4), 2.1 * (1 + k % 5)
        mu = (-1) ** k * 0.55 / n
        for dx in [-0.375, -0.125, 0.125, 0.375]:
            for dy in [-0.375, -0.125, 0.125, 0.375]:
                a, b = x + dx - cx, y + dy - cy
                truth += (
                    mu
                    / 16
                    * np.exp(
                        -0.5
                        * (
                            ((a * np.cos(phi) + b * np.sin(phi)) / sx) ** 2
                            + ((b * np.cos(phi) - a * np.sin(phi)) / sy) ** 2
                        )
                    )
                )
        sigma = np.hypot(sx * np.cos(theta + phi), sy * np.sin(theta + phi))
        d = u - (cx * np.cos(theta) - cy * np.sin(theta))
        sino += 2 * np.pi * sx * sy * mu * (ndtr((d + 0.5) / sigma) - ndtr((d - 0.5) / sigma))
rng = np.random.default_rng(args.seed)
counts = rng.poisson(args.photons * np.exp(-sino))
noisy = -np.log(np.maximum(counts, 1) / args.photons)
grid = tj.Grid(n, n, 1, 1.0, 1.0, 1.0)
det = tj.Detector(n, 1, 1.0, 1.0)
geom = tj.ParallelGeometry(grid, det, angles)
radius = np.hypot(x, y) / (n / 2)
methods = {}
metrics = {}
order = ["fourier", "fbp", "FBP response"]
args.output.mkdir(parents=True, exist_ok=True)
tag = f"{n}-{views}-I{args.photons}{'-texture' if args.texture else ''}"


def write_panels():
    for i, kind in enumerate(["clean", "noisy"]):
        side = min(n, 512)
        panel = Image.new("L", (4 * side, 2 * (side + 25)), 255)
        zoom = Image.new("L", panel.size, 255)
        zoomdraw = ImageDraw.Draw(zoom)
        draw = ImageDraw.Draw(panel)
        f, b = methods["fourier"][i], methods["fbp"][i]
        variant = order[2]
        for j, (label, data, lo, hi) in enumerate(
            [
                ("Truth", truth, 0, 2 / n),
                ("FBP", b, 0, 2 / n),
                ("Fourier", f, 0, 2 / n),
                (variant.title(), methods[variant][i], 0, 2 / n),
                ("Fourier - FBP", f - b, -0.4 / n, 0.4 / n),
                ("FBP - truth", b - truth, -0.4 / n, 0.4 / n),
                ("Fourier - truth", f - truth, -0.4 / n, 0.4 / n),
                (variant + " - FBP", methods[variant][i] - b, -0.4 / n, 0.4 / n),
            ]
        ):
            left, top = (j % 4) * side, (j // 4) * (side + 25)
            draw.text((left + 3, top + 4), label, fill="black")
            pixels = Image.fromarray(np.uint8(255 * np.clip((data - lo) / (hi - lo), 0, 1)))
            panel.paste(pixels.resize((side, side), Image.Resampling.BOX), (left, top + 25))
            if n > side:
                # Largest off-axis inclusion, including its lower boundary.
                x0, y0 = int(0.84 * n) - side // 2, int(0.685 * n) - side // 2
                label = label + " (1 px/px)"
                zoomdraw.text((left + 3, top + 4), label, fill=0)
                zoom.paste(pixels.crop((x0, y0, x0 + side, y0 + side)), (left, top + 25))
        if n > side:
            zoom.save(args.output / f"fourier-fbp-response-detail-{kind}-{tag}.png")
        panel.save(args.output / f"fourier-fbp-response-{kind}-{tag}.png")


for method in order:
    images = []
    for values in [sino, noisy]:
        scan = tj.Scan(values[:, None, :].astype("f"), geom)
        response = method == "FBP response"
        config = FourierConfig(filter="ramp") if response else None
        images.append(
            np.asarray(
                tj.reconstruct(scan, "fourier" if response else method, config=config).volume
            )[0]
        )
    clean, measured = images
    methods[method] = images
    row = {}
    for label, rec in zip(["clean", "noisy"], images):
        row[label] = []
        for lo, hi in [(0, 0.4), (0.4, 0.7), (0.7, 0.94), (0, 0.94)]:
            mask = (radius >= lo) & (radius < hi)
            row[label].append(
                float(np.linalg.norm((rec - truth)[mask]) / np.linalg.norm(truth[mask]))
            )
    freq = np.hypot(*np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n)))
    power = abs(np.fft.fft2(measured - clean) / n) ** 2
    row["noise_power"] = [
        float(power[(freq >= lo) & (freq < hi)].mean())
        for lo, hi in [(0, 0.1), (0.1, 0.3), (0.3, 0.5)]
    ]
    air = (radius > 0.96) & (radius < 1)
    interior = (radius < 0.90) & (abs(truth * n - 1) < 1e-4)
    row["artifact_rms_plateau"] = [
        float(np.sqrt(np.mean(((clean - truth)[mask] * n) ** 2))) for mask in [interior, air]
    ]
    # Equal-sized patches at three field radii. Match locations and windows
    # across algorithms and avoid wraparound at the edge of the square.
    width = max(16, min(96, n // 12))
    window = np.outer(np.hanning(width), np.hanning(width))
    local_f = np.hypot(*np.meshgrid(np.fft.fftfreq(width), np.fft.fftfreq(width)))
    residual_noise = measured - clean
    row["local_noise_power"] = []
    for rho in [0.12, 0.52, 0.84]:
        local = np.zeros_like(window)
        for phi in np.arange(8) * np.pi / 4:
            y0 = round((n - 1 - width) / 2 + rho * n / 2 * np.sin(phi))
            x0 = round((n - 1 - width) / 2 + rho * n / 2 * np.cos(phi))
            patch = residual_noise[y0 : y0 + width, x0 : x0 + width]
            spec = np.fft.fft2((patch - (patch * window).sum() / window.sum()) * window)
            local += abs(spec) ** 2 / (8 * (window**2).sum())
        row["local_noise_power"].append(
            [
                float(local[(local_f >= lo) & (local_f < hi)].mean())
                for lo, hi in [(0, 0.1), (0.1, 0.3), (0.3, 0.5)]
            ]
        )
    row["edge_width_px"] = []
    for cx, cy, r, amp in disks[1:3]:
        distance = np.hypot(x - cx, y - cy) - r
        centres = np.arange(-3, 3.01, 0.25)
        esf = np.array(
            [((clean[(abs(distance - c) < 0.125)].mean() - 1 / n) / amp) for c in centres]
        )
        good = np.isfinite(esf)
        pos = np.interp([0.9, 0.1], np.maximum.accumulate(esf[good][::-1]), centres[good][::-1])
        row["edge_width_px"].append(float(pos[1] - pos[0]))
    if "fbp" in methods:
        mask = radius < 0.94
        row["relative_to_fbp"] = [
            float(np.linalg.norm((im - ref)[mask]) / np.linalg.norm(ref[mask]))
            for im, ref in zip(images, methods["fbp"])
        ]
    metrics[method] = row
    print(method, json.dumps(row), flush=True)
    (args.output / f"response-metrics-{tag}.json").write_text(json.dumps(metrics, indent=2) + "\n")
    if method == order[2]:
        write_panels()
