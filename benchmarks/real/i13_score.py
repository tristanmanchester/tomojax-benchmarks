"""Score row 1080 against Savu in physical units, without fitting scale or pose."""

import argparse
import json

import h5py
import numpy as np
from scipy import ndimage as ndi


def sample(image):
    blurred = ndi.gaussian_filter(image, 8)
    labels, _ = ndi.label(blurred > 0.0008)
    largest = np.argmax(np.bincount(labels.ravel())[1:]) + 1
    return ndi.binary_erosion(ndi.binary_fill_holes(labels == largest), iterations=8)


def metrics(a, reference, mask):
    x, y = np.asarray(a[mask], dtype=float), np.asarray(reference[mask], dtype=float)
    return dict(
        relative_l2=float(np.linalg.norm(x - y) / np.linalg.norm(y)),
        rmse=float(np.sqrt(np.mean((x - y) ** 2))),
        correlation=float(np.corrcoef(x, y)[0, 1]),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("savu", help="Savu ASTRA reconstruction HDF5")
    parser.add_argument("volume", help="single-row TomoJAX NPY volume")
    args = parser.parse_args()
    with h5py.File(args.savu) as h:
        reference = h["4-AstraReconGpu-tomo/data"][:, 1080 - 300, :]
    mask = sample(reference)
    result = metrics(np.load(args.volume)[0], reference, mask)
    print(json.dumps(dict(mask_pixels=int(mask.sum()), **result), allow_nan=False))
