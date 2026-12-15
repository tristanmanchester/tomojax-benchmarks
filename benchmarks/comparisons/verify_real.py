"""Predict untouched views and compare before/after FBP planes using the same output geometry."""

import numpy as np
import tomojax as tj
from tomojax._workflow.smooth_alignment import transfer_alignment


def validation(full, train, result, take, output):
    index = np.arange(len(take))
    # Keep only bracketed held-out views. Choose a systematic sample for projection scoring.
    eligible = index[(~take) & (index > index[take][0]) & (index < index[take][-1])]
    eligible = eligible[
        np.linspace(0, len(eligible) - 1, min(120, len(eligible))).round().astype(int)
    ]
    test = full.selected(eligible)
    after = transfer_alignment(
        train,
        test,
        result,
        training_segments=np.zeros(len(train.angles), int),
        held_segments=np.zeros(len(test.angles), int),
        local="translations" in result.info["fit"] or "rotations" in result.info["fit"],
    )
    b = result.info["detector_binning"]
    ret, joint = {}, {}
    for label, samples, held in [("nominal", train, test), ("fitted", result.scan, after)]:
        # Same FBP on training data in each arm. Bound the reconstruction cost to the working grid.
        g = result.grid
        samples = samples.binned(b)
        held = held.binned(b)
        image = np.asarray(tj.reconstruct(samples, "fbp", grid=g).volume)
        ret[label] = error(held, image, g)
        joint[label] = error(held, result.image, g)
        z, h, w = image.shape
        np.savez(
            output / f"fbp-{label}.npz",
            xy=image[z // 2],
            xz=image[:, h // 2],
            yz=image[:, :, w // 2],
        )
    return dict(views=len(eligible), detector_binning=b, rmse=ret, fixed_joint_image_rmse=joint)


def error(held, image, grid):
    residual = np.asarray(tj.project(held.geometry, image, grid=grid)) - held.projections
    # Profile offset and vertical linear ramp identically in both arms.
    v = np.linspace(-1, 1, residual.shape[1])[None, :, None]
    residual -= residual.mean((1, 2), keepdims=True)
    residual -= v * (residual * v).mean((1, 2), keepdims=True) / (v * v).mean()
    return float(np.sqrt(np.mean(residual.astype("f8") ** 2)))
