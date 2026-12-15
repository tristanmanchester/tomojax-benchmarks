"""Compare TomoJAX's saved check slice with the exact preceding harness row."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(before: np.ndarray, after: np.ndarray) -> dict:
    """Use the harness sample disc and retain unscaled attenuation differences."""
    if before.shape != after.shape or before.ndim != 2 or before.shape[0] != before.shape[1]:
        raise ValueError(f"check slice shapes disagree: {before.shape}, {after.shape}")
    n = before.shape[0]
    y, x = np.ogrid[:n, :n]
    disc = (y - n / 2) ** 2 + (x - n / 2) ** 2 < (0.33 * n) ** 2
    old, new = before[disc].astype(np.float64), after[disc].astype(np.float64)
    if not np.isfinite(old).all() or not np.isfinite(new).all():
        raise ValueError("non-finite sample in a check slice")
    p01, p99 = np.percentile(old, (1, 99))
    contrast = p99 - p01
    difference = new - old
    old_centered = old - old.mean()
    slope = float(np.dot(old_centered, new - new.mean()) / np.dot(old_centered, old_centered))
    return {
        "contrast_p99_p01": float(contrast),
        "correlation": float(np.corrcoef(old, new)[0, 1]),
        "slope_new_on_old": slope,
        "intercept_new_on_old": float(new.mean() - slope * old.mean()),
        "mean_pct_contrast": float(100 * difference.mean() / contrast),
        "rms_pct_contrast": float(100 * np.sqrt(np.mean(difference**2)) / contrast),
        "p99_abs_pct_contrast": float(100 * np.percentile(np.abs(difference), 99) / contrast),
        "max_abs_pct_contrast": float(100 * np.max(np.abs(difference)) / contrast),
        "affine_residual_rms_pct_contrast": float(
            100 * np.std(difference - (slope - 1) * old) / contrast
        ),
    }


def main() -> None:
    """Read completed repeats from a new root and each supplied dated baseline."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("current", type=Path)
    parser.add_argument("baseline", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = []
    for path in sorted(args.current.glob("results/*-tomojax-*-pipeline-*/rep[0-9].json")):
        result = json.loads(path.read_text())
        case_id = result["case"]["id"]
        current = np.load(result["check_slice"], mmap_mode="r")
        for root in args.baseline:
            # The first repeat is also the reference used by agree.py.
            reference = root / "results" / case_id / "rep1.json"
            if not reference.is_file():
                continue
            previous = json.loads(reference.read_text())
            earlier = np.load(previous["check_slice"], mmap_mode="r")
            records.append(
                {
                    "case": case_id,
                    "rep": result["rep"],
                    "baseline": str(root),
                    "baseline_job": previous["slurm_job"],
                    "baseline_version": previous["versions"],
                    **compare(earlier, current),
                }
            )
    args.output.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()
