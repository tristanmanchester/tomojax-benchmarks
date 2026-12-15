"""Instrument a separate diagnostic repeat without changing the engine checkout."""

import functools
import logging
import re
import time
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from importlib import import_module
from unittest.mock import patch

import jax

# Boundaries in the engine revision used by the December 2026 run. The public
# Python worker runs without these hooks for each of the headline repeats.
BOUNDARIES = (
    ("read", "tomojax._data._io_frames", "Hdf5Frames._read"),
    ("read", "tomojax._data._io_frames", "Hdf5Frames.sampled_rows"),
    ("calibrate", "tomojax.corrections.calibration", "calibration"),
    ("correct", "tomojax.corrections.source", "first_pass"),
    ("correct", "tomojax.corrections.calibration", "Calibration.device_fields"),
    ("compile", "cupy.cuda.compiler", "compile_using_nvrtc"),
    ("fft_plan", "tomojax.recon._fourier_backend", "FourierPlan.__init__"),
    ("recon_including_io", "tomojax.recon.fbp_host", "_fbp_from_host"),
    ("fft_wait", "tomojax.recon._fourier_backend", "PendingSlab.wait"),
    ("write", "tomojax.recon.fbp_host", "copy_to_host"),
    ("write", "tomojax.recon._fourier_devices", "store"),
)


def interval_seconds(intervals):
    """Measure the union of intervals so concurrent threads count once."""
    last = total = 0.0
    for start, stop in sorted(intervals):
        total += max(0.0, stop - max(last, start))
        last = max(last, stop)
    return round(total, 3)


class CompileEvents(logging.Handler):
    """Record XLA compilation durations from JAX's compilation log."""

    def __init__(self, intervals):
        super().__init__()
        self.intervals = intervals

    def emit(self, record):
        match = re.fullmatch(r"Finished XLA compilation of .* in ([\d.]+) sec", record.getMessage())
        if match:
            stop = time.perf_counter()
            self.intervals.append((stop - float(match[1]), stop))


@contextmanager
def measure(spec):
    """Keep inclusive wall intervals for the I/O, correction, and compute stages."""
    intervals = defaultdict(list)
    compilations = CompileEvents(intervals["compile"])
    logger = logging.getLogger("jax")
    start = time.perf_counter()
    with ExitStack() as patches:
        logger.addHandler(compilations)
        patches.callback(logger.removeHandler, compilations)
        before = jax.config.jax_log_compiles
        jax.config.update("jax_log_compiles", True)
        patches.callback(jax.config.update, "jax_log_compiles", before)
        for stage, module_name, target in BOUNDARIES:
            owner = import_module(module_name)
            *ancestors, name = target.split(".")
            for attribute in ancestors:
                owner = getattr(owner, attribute)
            original = getattr(owner, name)

            def wrapped(*args, original=original, stage=stage, target=target, **kwargs):
                entered = time.perf_counter()
                try:
                    result = original(*args, **kwargs)
                    # Production already waits on this same scalar to check the input.
                    if target == "first_pass":
                        result[2].block_until_ready()
                    return result
                finally:
                    intervals[stage].append((entered, time.perf_counter()))

            patches.enter_context(patch.object(owner, name, functools.wraps(original)(wrapped)))
        yield
    seconds = {stage: interval_seconds(spans) for stage, spans in sorted(intervals.items())}
    seconds["correct_including_calibration"] = interval_seconds(
        intervals["correct"] + intervals["calibrate"]
    )
    occupied = [
        span
        for stage in ("read", "correct", "calibrate", "compile", "write")
        for span in intervals[stage]
    ]
    seconds["occupied_union"] = interval_seconds(occupied)
    spec.result["profile"] = {
        "wall_s": round(time.perf_counter() - start, 3),
        "interval_union_s": seconds,
        "calls": {stage: len(spans) for stage, spans in sorted(intervals.items())},
    }
