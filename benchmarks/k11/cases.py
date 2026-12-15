"""What the harness runs: scans, regions, libraries and the case matrix.

A case is one library running one method, in one mode, on one region of one scan,
with a number of GPUs of one model. Its id names its results:
``results/<case id>/rep<k>.json``. Standard library only, so every environment can
import it.

Modes:

- ``staged``: one process per GPU runs read, correct, reconstruct and write to
  completion one after the other, band of rows by band of rows, each stage timed.
- ``pipeline``: the library's own file-to-volume path (a CLI, or TomoJAX's
  ``reconstruct`` with an on-disk output), which overlaps the stages; total time only,
  plus whatever stage times the library reports itself.

Several GPUs: the harness splits the region's rows into one contiguous band per
GPU and runs one process per band (``split = "rows"``), except for libraries with
their own multi-GPU launcher (httomo: MPI, TomoJAX: visible devices). Iterative methods fit as
``method="cgls"`` with ``params=(("iterations", 50),)``.
"""

from __future__ import annotations

import os
import shlex
import sys
from dataclasses import asdict, dataclass

W = os.environ["W"]
H = os.environ.get("HARNESS_ROOT", f"{W}/agents/remeasure/harness")


@dataclass(frozen=True)
class Scan:
    name: str
    nxs: str
    rows: int
    cols: int
    pixel_um: float
    # Rotation axis as a detector column, pixel centres at 0, 1, ..., cols - 1.
    # Each worker converts this one number to its library's convention.
    axis_col: float
    check_row: int = 1080  # the detector row whose slice every case keeps


SCANS = {
    "k11-52544": Scan(
        name="k11-52544",
        nxs=os.path.join(os.environ["NEXUS"], "k11-52544.nxs"),
        rows=2160,
        cols=2560,
        pixel_um=0.54,
        # TomoJAX's fitted centre, +1.2866124 um from the detector middle (1279.5).
        axis_col=1279.5 - 1.2866123589714553 / 0.54,
    ),
    # sim_scan.py: the same layout, angles and axis, 32 rows of a phantom with a known slice.
    "k11-sim": Scan(
        name="k11-sim",
        nxs=f"{os.environ.get('SIM_ROOT', W + '/agents/remeasure/sim')}/k11-sim.nxs",
        rows=32,
        cols=2560,
        pixel_um=0.54,
        axis_col=1279.5 - 1.2866123589714553 / 0.54,
        check_row=16,
    ),
}

# Detector rows [first, last) of each region; both regions contain row 1080, the
# slice every library's agreement is checked on.
REGIONS = {
    "full": (0, 2160),
    "band256": (952, 1208),
    "band16": (1072, 1088),
    "all32": (0, 32),
}
CHECK_ROW = 1080

# Rows per band in staged mode: whole-scan stacks do not fit a 366 GB node, so
# staged workers go band by band, the way Nabu's own pipeline does (280 rows).
STAGED_BAND_ROWS = 272


@dataclass(frozen=True)
class Library:
    """How to start a worker: a shell prefix that ends in the Python to use."""

    python: str
    split: str = "rows"  # "rows" (one process per band), "mpi", or "devices"
    worker: str = ""  # workers/<worker>_worker.py; the library's name when empty


def interpreter(library):
    return shlex.quote(os.environ.get(library.upper() + "_PYTHON", sys.executable))


LIBRARIES = {
    "tomojax": Library(interpreter("tomojax"), split="devices"),
    "tomojax-nexus": Library(interpreter("tomojax"), split="devices"),
    "astra": Library(interpreter("astra")),
    "tigre": Library(interpreter("tigre")),
    "tigre-native": Library(interpreter("tigre"), split="devices", worker="tigre"),
    "leap": Library(interpreter("leap")),
    "leap-native": Library(interpreter("leap"), split="devices", worker="leap"),
    "tomopy": Library(interpreter("tomopy")),
    "cil": Library(interpreter("cil")),
    "tomocupy": Library(interpreter("tomocupy")),
    "nabu": Library(interpreter("nabu")),
    "httomo": Library(interpreter("httomo"), split="mpi"),
}


@dataclass(frozen=True)
class Case:
    library: str
    method: str
    mode: str  # "staged" or "pipeline"
    scan: str
    region: str
    gpus: int  # 0 = CPU only
    gpu_model: str  # "v100s" or "blackwell": the node the case runs on
    params: tuple[tuple[str, object], ...] = ()

    @property
    def id(self) -> str:
        extra = "".join(f"-{k}{v}" for k, v in self.params)
        where = (
            f"{self.gpus}x{self.gpu_model}" if self.gpus else f"cpu-{self.gpu_model}"
        )
        return f"{self.scan}-{self.region}-{self.library}-{self.method}-{self.mode}{extra}-{where}"

    @property
    def rows(self) -> tuple[int, int]:
        return REGIONS[self.region]

    def as_dict(self) -> dict:
        return asdict(self) | {"id": self.id}


# (library, method, mode, runs on a GPU)
ANALYTIC = [
    ("tomojax", "fourier", "pipeline", True),
    ("tomojax", "fbp", "pipeline", True),
    ("tomojax-nexus", "fourier", "pipeline", True),
    ("tomojax-nexus", "fbp", "pipeline", True),
    # TomoJAX's Fourier inverse with the ramp detector response of FBP (FourierConfig(filter="ramp")).
    ("tomojax", "fourier-ramp", "pipeline", True),
    ("tomojax-nexus", "fourier-ramp", "pipeline", True),
    ("tomocupy", "fourierrec", "pipeline", True),
    ("tomocupy", "linerec", "pipeline", True),
    ("tomocupy", "lprec", "pipeline", True),
    ("tomocupy", "fourierrec-parzen", "pipeline", True),
    ("tomojax", "fourier-shepp-logan", "pipeline", True),
    ("nabu", "fbp", "pipeline", True),
    ("nabu", "hbp", "pipeline", True),
    ("httomo", "fbp", "pipeline", True),
    ("httomo", "lprec", "pipeline", True),
    ("astra", "fbp", "staged", True),
    ("tigre", "fbp", "staged", True),
    ("tigre-native", "fbp", "staged", True),
    ("leap", "fbp", "staged", True),
    ("leap-native", "fbp", "staged", True),
    ("cil", "fbp", "staged", True),
    ("tomopy", "gridrec", "staged", False),
]
GPU_COUNTS = {"v100s": (1, 4), "blackwell": (1, 8)}


def matrix() -> list[Case]:
    cases = []
    for model, counts in GPU_COUNTS.items():
        for region in ("full", "band256"):
            for library, method, mode, gpu in ANALYTIC:
                for n in counts if gpu else (0,):
                    if library.endswith("-native") and n == 1:
                        continue  # the native multi-GPU mode on one GPU is the plain case
                    cases.append(
                        Case(library, method, mode, "k11-52544", region, n, model)
                    )
    return cases


# Axis-convention checks: the same library with the axis moved by `shift` pixels, on 16
# rows. The shift whose slice agrees best with the others fixes the worker's convention.
PROBES = {
    ("tigre", "fbp", "staged"): (0.0, 4.267, 4.767, 5.267),
    ("tomocupy", "fourierrec", "pipeline"): (-1.0, -0.5, 0.0, 0.5),
    ("leap", "fbp", "staged"): (-0.5, 0.0, 0.5),
    ("tomopy", "gridrec", "staged"): (-1.0, -0.5, 0.0, 0.5),
    ("httomo", "fbp", "pipeline"): (-0.5, 0.0, 0.5),
}


def pilots() -> list[Case]:
    """16-row runs of every library on one and on all GPUs, to check each worker before timing."""
    cases = []
    for model, counts in GPU_COUNTS.items():
        for library, method, mode, gpu in ANALYTIC:
            for n in counts if gpu else (0,):
                if library.endswith("-native") and n == 1:
                    continue
                cases.append(
                    Case(library, method, mode, "k11-52544", "band16", n, model)
                )
    return cases


# tomocupy's sinogram chunk (default 8), tried on the 256-row band on one GPU.
TOMOCUPY_CHUNKS = (8, 16, 32, 64)


def tomocupy_chunks() -> list[Case]:
    return [
        Case(
            "tomocupy",
            method,
            "pipeline",
            "k11-52544",
            "band256",
            1,
            model,
            (("nsino", k),),
        )
        for model in GPU_COUNTS
        for method in ("fourierrec", "linerec")
        for k in TOMOCUPY_CHUNKS
    ]


def sim_cases() -> list[Case]:
    """Every library on one GPU on the synthetic twin, for image quality against its truth."""
    return [
        Case(library, method, mode, "k11-sim", "all32", 1 if gpu else 0, model)
        for model in GPU_COUNTS
        for library, method, mode, gpu in ANALYTIC
        # The command line cannot take the axis (k11 files do not record it): same method as tomojax.
        if not library.endswith("-native") and library != "tomojax-nexus"
    ]


def probes() -> list[Case]:
    return [
        Case(
            lib,
            method,
            mode,
            "k11-52544",
            "band16",
            0 if lib == "tomopy" else 1,
            "v100s",
            (("shift", s),),
        )
        for (lib, method, mode), shifts in PROBES.items()
        for s in shifts
    ]


def chunk_trials() -> list[Case]:
    """Repeat the settings that fit each card in the pilot, at full and band scale."""
    return [
        Case(
            "tomocupy",
            method,
            "pipeline",
            "k11-52544",
            region,
            count,
            model,
            (("nsino", chunk),),
        )
        for model, counts in GPU_COUNTS.items()
        for count in counts
        for region in ("full", "band256")
        for method in ("fourierrec", "linerec", "lprec", "fourierrec-parzen")
        for chunk in ((16, 32) if model == "blackwell" else (16,))
    ]


CASES = {
    c.id: c
    for c in matrix()
    + probes()
    + pilots()
    + tomocupy_chunks()
    + sim_cases()
    + chunk_trials()
}
