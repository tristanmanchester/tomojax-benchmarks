"""A synthetic twin of k11-52544 with a known slice, to score each library's image quality.

    python sim_scan.py OUT_DIR

Same file layout, frame order, angles and rotation axis as k11-52544 (8,000 views over
180 degrees, 200 flats, 200 darks, 2,560 columns of 0.54 um), but 32 detector rows of a
z-invariant phantom: a 1,000-pixel-radius cylinder holding disks of 3 to 200 pixels
radius at several contrasts. Line integrals are exact chords, averaged over four
sub-rays across each detector pixel. Counts are Poisson at the flat level, over a fixed
detector gain that the flats share (so flat-field correction removes it), plus a dark
level. The truth is the phantom averaged over 4 x 4 sub-pixels.

Writes OUT_DIR/k11-sim/k11-sim-imaging.h5 (the frames), OUT_DIR/k11-sim.nxs (a copy of
the scan's NeXus file with its links pointed at the new frames and at the original
metadata files) and OUT_DIR/truth.npy (2,560 x 2,560, attenuation per pixel).
"""

import os
import shutil
import sys

import h5py
import numpy as np

NXS = os.path.join(os.environ["NEXUS"], "k11-52544.nxs")
ROWS, COLS = 32, 2560
AXIS_COL = 1279.5 - 1.2866123589714553 / 0.54  # cases.SCANS["k11-52544"].axis_col
FLAT, DARK = 20000.0, 100.0
MU = 7.5e-4  # cylinder attenuation per pixel: 1.5 through its diameter

# (x, y, radius) in pixels from the rotation axis, attenuation relative to MU.
DISKS = [(0.0, 0.0, 1000.0, 1.0)]
rng = np.random.default_rng(52544)
for radius, contrast, count in [(200, 0.5, 3), (80, -0.4, 5), (40, 0.8, 8), (15, 1.5, 12), (6, 2.0, 16), (3, 3.0, 20)]:
    placed = 0
    while placed < count:
        r = 800 * np.sqrt(rng.random())
        t = 2 * np.pi * rng.random()
        x, y = r * np.cos(t), r * np.sin(t)
        if all(np.hypot(x - a, y - b) > radius + c + 10 for a, b, c, _ in DISKS[1:]):
            DISKS.append((x, y, float(radius), contrast))
            placed += 1


def chords(theta: np.ndarray) -> np.ndarray:
    """Line integrals (views, cols), four sub-rays per pixel."""
    u = (np.arange(COLS)[None, :] - AXIS_COL)
    out = np.zeros((len(theta), COLS))
    c, s = np.cos(theta)[:, None], np.sin(theta)[:, None]
    for sub in (-0.375, -0.125, 0.125, 0.375):
        for x, y, r, k in DISKS:
            d = u + sub - (x * c + y * s)
            out += 0.25 * k * MU * 2 * np.sqrt(np.maximum(r * r - d * d, 0.0))
    return out


def truth() -> np.ndarray:
    """The slice on the (cols, cols) grid centred on the axis column, 4 x 4 sub-pixels."""
    img = np.zeros((COLS, COLS))
    for sy in (-0.375, -0.125, 0.125, 0.375):
        for sx in (-0.375, -0.125, 0.125, 0.375):
            y = (np.arange(COLS)[:, None] - (COLS - 1) / 2) + sy
            x = (np.arange(COLS)[None, :] - (COLS - 1) / 2) + sx
            for a, b, r, k in DISKS:
                img += 0.0625 * k * MU * ((x - a) ** 2 + (y - b) ** 2 <= r * r)
    return img.astype(np.float32)


def relink(group: h5py.Group, imaging: str, meta_dir: str) -> None:
    for name in list(group):
        link = group.get(name, getlink=True)
        if isinstance(link, h5py.ExternalLink):
            base = os.path.basename(link.filename)
            target = imaging if base.endswith("-imaging.h5") else f"{meta_dir}/{base}"
            path = link.path
            del group[name]
            group[name] = h5py.ExternalLink(target, path)
        elif isinstance(link, h5py.HardLink) and isinstance(group[name], h5py.Group):
            relink(group[name], imaging, meta_dir)


def main(out: str) -> None:
    os.makedirs(f"{out}/k11-sim", exist_ok=True)
    src = os.path.dirname(NXS)
    for base in ("k11-52544-detectorPanda.h5", "k11-52544-EtherCAT.h5", "k11-52544-pcompPanda.h5"):
        dst = f"{out}/k11-sim/{base}"
        if not os.path.lexists(dst):
            os.symlink(f"{src}/k11-52544/{base}", dst)
    with h5py.File(NXS, "r") as f:
        key = f["/entry/tomo_entry/instrument/detector/image_key"][()]
        theta = np.deg2rad(f["/entry/imaging/gts_theta"][()])
    gain = (1.0 + 0.05 * np.sin(np.arange(COLS) / 97.0))[None, :] * (1.0 + 0.03 * np.cos(np.arange(ROWS) / 7.0))[:, None]
    frames = f"{out}/k11-sim/k11-sim-imaging.h5"
    with h5py.File(frames + ".tmp", "w") as h:
        d = h.create_dataset("/entry/detector/detector", (len(key), ROWS, COLS), np.uint16, chunks=(1, ROWS, COLS))
        sample = np.flatnonzero(key == 0)
        for start in range(0, len(key), 400):
            idx = np.arange(start, min(start + 400, len(key)))
            p = np.zeros((len(idx), COLS))
            s = key[idx] == 0
            p[s] = chords(theta[idx[s]])
            expected = np.where((key[idx] == 2)[:, None, None], 0.0, FLAT * gain[None] * np.exp(-p)[:, None, :])
            counts = rng.poisson(expected) + rng.poisson(DARK, size=expected.shape)
            d[idx[0] : idx[-1] + 1] = np.minimum(counts, 65535).astype(np.uint16)
        assert len(sample) == 8000
    os.replace(frames + ".tmp", frames)
    nxs = f"{out}/k11-sim.nxs"
    shutil.copyfile(NXS, nxs + ".tmp")
    with h5py.File(nxs + ".tmp", "r+") as f:
        relink(f, "k11-sim/k11-sim-imaging.h5", "k11-sim")
    os.replace(nxs + ".tmp", nxs)
    np.save(f"{out}/truth.npy", truth())
    print(len(DISKS), "disks;", nxs)


if __name__ == "__main__":
    main(sys.argv[1])
