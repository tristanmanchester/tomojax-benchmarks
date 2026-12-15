"""Run benchmark cases on this node, one repeat at a time, skipping finished repeats.

    python run.py --gpus 1,4 [--match REGEX] [--reps 3] [--timeout 7200]

Runs every case in ``cases.CASES`` for this node's GPU model whose GPU count is in
``--gpus`` (0 = the CPU-only cases) and whose id matches ``--match``. Repeat k of
every case runs before repeat k + 1 of any, so slow drift in the file system spreads
over all libraries. A finished repeat is ``results/<case>/rep<k>.json``, written
atomically; a rerun or a requeued job does only what is missing. A failed repeat
writes ``rep<k>.failed.json``, is not retried in the same job, and is retried by the
next one.

Each repeat starts fresh worker processes (one per GPU, or one MPI launch), times
the whole job from launch to the volume flushed to disk, samples GPU memory and
use every half second, keeps the check slice, and deletes the volume.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

import numpy as np

from common import layout
from cases import CASES, H, LIBRARIES, SCANS, STAGED_BAND_ROWS, Case

HERE = os.path.dirname(os.path.abspath(__file__))
# Inputs a library reads instead of the scan file: (kind, path pattern).
# Libraries with no reader of their own read the row-band copy, the layout h5py reads well.
ROWBANDS = ("rowbands", H + "/inputs/{scan}_rowbands.h5")
INPUTS = {
    "tomocupy": ROWBANDS, "astra": ROWBANDS, "tigre": ROWBANDS, "leap": ROWBANDS, "cil": ROWBANDS, "tomopy": ROWBANDS,
    "tigre-native": ROWBANDS, "leap-native": ROWBANDS,
    "nabu": ("nxtomo", H + "/inputs/{scan}_nxtomo.nx"),
}


def sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()


def allocated_gpus() -> list[dict]:
    """This job's GPUs, in the order Slurm lists them."""
    rows = sh("nvidia-smi --query-gpu=index,uuid,name,driver_version,memory.total --format=csv,noheader")
    gpus = [dict(zip(("index", "uuid", "name", "driver", "memory"), (x.strip() for x in r.split(",")))) for r in rows.splitlines()]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible and len(gpus) > len(visible.split(",")):  # devices not confined: pick Slurm's
        gpus = [gpus[int(i)] for i in visible.split(",")]
    return gpus


def gpu_model(name: str) -> str:
    if "V100S" in name:
        return "v100s"
    if "Blackwell" in name:
        return "blackwell"
    raise SystemExit(f"no cases for GPU {name!r}")


class GpuMonitor:
    """Peak memory and mean use of each GPU, sampled by nvidia-smi every 0.5 s."""

    def __init__(self, uuids: list[str]):
        self.uuids = uuids
        self.peak = {u: 0 for u in uuids}
        self.util: dict[str, list[int]] = {u: [] for u in uuids}
        self.samples = {u: [] for u in uuids}
        self.reader = None
        self.proc = None

    def __enter__(self):
        if self.uuids:
            self.proc = subprocess.Popen(
                ["nvidia-smi", "--query-gpu=uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits", "-lms", "500"],
                stdout=subprocess.PIPE, text=True,
            )
            self.reader = threading.Thread(target=self._read, daemon=True)
            self.reader.start()
        return self

    def _read(self):
        for line in self.proc.stdout:
            uuid, mem, util = (x.strip() for x in line.split(","))
            if uuid in self.peak:
                self.peak[uuid] = max(self.peak[uuid], int(mem))
                self.util[uuid].append(int(util))
                self.samples[uuid].append([round(time.time(), 3), int(util), int(mem)])

    def __exit__(self, *exc):
        if self.proc:
            self.proc.terminate()
            self.proc.wait()
            self.reader.join()

    def summary(self) -> list[dict]:
        return [
            {"uuid": u, "peak_mib": self.peak[u], "time_util_mib": self.samples[u], "mean_util_pct": round(float(np.mean(self.util[u])), 1) if self.util[u] else None}
            for u in self.uuids
        ]


def ensure_input(case: Case) -> str:
    """The file this case's library reads; makes it (timed, once per scan) if missing."""
    if case.library not in INPUTS:
        return SCANS[case.scan].nxs
    kind, pattern = INPUTS[case.library]
    path = pattern.format(scan=case.scan)
    if kind == "nxtomo":  # built over the row-band copy
        ensure_input(Case("tomocupy", "", "", case.scan, case.region, 0, case.gpu_model))
    if not os.path.exists(path):
        result = f"{H}/results/prepare/{case.scan}-{kind}.json"
        subprocess.run([sys.executable, f"{HERE}/prepare.py", case.scan, kind, path, result], check=True, cwd=HERE)
    return path


def warm_input(case: Case, source: str) -> dict:
    """Read every backing file once on the assigned node before starting the timer."""
    scan = SCANS[case.scan]
    if source == scan.nxs:
        backing = layout(scan.nxs)["raw_file"]
    else:
        backing = ROWBANDS[1].format(scan=case.scan)
    start = time.monotonic()
    buf = bytearray(8 * 1024 * 1024)
    paths = list(dict.fromkeys([scan.nxs, source, backing]))
    for path in paths:
        with open(path, "rb", buffering=0) as stream:
            while stream.readinto(buf):
                pass
    return {"seconds": round(time.monotonic() - start, 2), "files": paths}


def new_volume(path: str, rows: int, cols: int) -> int:
    """A float32 (rows, cols, cols) .npy of the right size; returns its header length."""
    with open(path, "wb") as f:
        np.lib.format.write_array_header_2_0(f, {"descr": "<f4", "fortran_order": False, "shape": (rows, cols, cols)})
        header = f.tell()
        f.truncate(header + rows * cols * cols * 4)
    return header


def run_repeat(case: Case, rep: int, gpus: list[dict], cpus: int, order: int, timeout: float) -> dict:
    scan, lib = SCANS[case.scan], LIBRARIES[case.library]
    r0, r1 = case.rows
    work = f"{H}/runs/{case.id}/rep{rep}"
    shutil.rmtree(work, ignore_errors=True)
    os.makedirs(work)
    os.makedirs(f"{H}/volumes", exist_ok=True)
    source = ensure_input(case)
    to_volume = case.mode == "staged" or case.library == "tomojax"
    out = f"{H}/volumes/{case.id}" + (".npy" if to_volume else "")
    if to_volume:
        header = new_volume(out, r1 - r0, scan.cols)
    else:
        header = 0
        shutil.rmtree(out, ignore_errors=True)

    used = gpus[: case.gpus]
    if case.gpus == 0 or lib.split in {"mpi", "devices"}:
        plan = [((r0, r1), used)]
    else:  # one process per GPU, each a contiguous band of rows
        edges = np.linspace(r0, r1, len(used) + 1).round().astype(int)
        plan = [((int(a), int(b)), [g]) for a, b, g in zip(edges[:-1], edges[1:], used)]
    threads = max(1, cpus // (1 if lib.split == "devices" else max(1, len(used))))

    input_warmup = warm_input(case, source)
    procs = []
    launched = 0.0
    with GpuMonitor([g["uuid"] for g in used]) as monitor:
        for i, (rows, devices) in enumerate(plan):
            wdir = f"{work}/w{i}"
            os.makedirs(wdir)
            spec = {
                "case": case.as_dict(), "scan": scan.__dict__, "rows": rows, "region_rows": [r0, r1],
                "check_row": scan.check_row, "out": out if to_volume else f"{out}/w{i}", "header_len": header,
                "work": wdir, "threads": threads, "band_rows": STAGED_BAND_ROWS,
                "input": source, "gpus": len(devices),
            }
            # Compiled kernels start cold for every worker and repeat.
            cache = f"{wdir}/cache"
            os.makedirs(cache)
            env = os.environ | {
                "XDG_CACHE_HOME": cache, "CUPY_CACHE_DIR": f"{cache}/cupy",
                "CUDA_CACHE_PATH": f"{cache}/cuda", "NUMBA_CACHE_DIR": f"{cache}/numba",
                "JAX_COMPILATION_CACHE_DIR": f"{cache}/jax",
                "CUDA_VISIBLE_DEVICES": ",".join(g["uuid"] for g in devices),
                "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
                "OMP_NUM_THREADS": str(threads),
                "NUMEXPR_MAX_THREADS": str(threads),
            }
            command = f"{lib.python} {HERE}/workers/{lib.worker or case.library}_worker.py {wdir}/spec.json"
            log = open(f"{wdir}/worker.log", "w")
            with open(f"{wdir}/spec.json", "w") as f:
                spec["launched_at"] = time.time()
                json.dump(spec, f, indent=1)
            if i == 0:
                launched = time.time()
            procs.append((subprocess.Popen(["bash", "-c", command], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True), log))
        deadline = launched + timeout
        codes = []
        for p, log in procs:
            try:
                codes.append(p.wait(timeout=max(1.0, deadline - time.time())))
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, signal.SIGKILL)
                p.wait()
                codes.append("timeout")
            log.close()
    total = time.time() - launched

    workers = []
    for i in range(len(plan)):
        path = f"{work}/w{i}/result.json"
        workers.append(json.load(open(path)) if os.path.exists(path) else None)
    if to_volume:
        os.remove(out)
    else:
        shutil.rmtree(out, ignore_errors=True)
    slices = [f"{work}/w{i}/slice.npy" for i in range(len(plan)) if os.path.exists(f"{work}/w{i}/slice.npy")]
    result = {
        "case": case.as_dict(), "rep": rep, "order_in_job": order,
        "status": "ok" if all(c == 0 for c in codes) and all(workers) and slices else "failed",
        "exit_codes": codes, "launch_at": launched, "worker_exit_s": round(total, 2),
        "node": socket.gethostname(), "slurm_job": os.environ.get("SLURM_JOB_ID"),
        "cpus": cpus, "gpus": used, "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "gpu_use": monitor.summary(), "input": source, "input_warmup": input_warmup, "check_slice": slices[0] if slices else None,
        "workers": workers, "split": "rows" if len(plan) > 1 else (lib.split if case.gpus > 1 else "none"),
    }
    if result["status"] == "ok":
        slowest = max(workers, key=lambda w: w["durable_at"])
        result["total_s"] = round(slowest["durable_at"] - launched, 2)
        result["stages"] = slowest["stages"]
        result["versions"] = workers[0]["versions"]
        result["host_peak_gib"] = round(sum(w["host_peak_gib"] for w in workers), 2)
    else:
        result["log_tails"] = [open(f"{work}/w{i}/worker.log", errors="replace").read()[-3000:] for i in range(len(plan))]
    return result


def save(result: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(result, f, indent=1)
    os.replace(path + ".tmp", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default="1", help="GPU counts to run, e.g. 0,1,4 (0 = CPU-only cases)")
    ap.add_argument("--match", default=".", help="regex on case ids")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--timeout", type=float, default=7200, help="seconds per repeat")
    ap.add_argument("--httomo-max-rank-gib", type=int, help="optional per-rank limit for httomo block sizing")
    args = ap.parse_args()
    if args.httomo_max_rank_gib is not None:
        os.environ["HTTOMO_MAX_RANK_GIB"] = str(args.httomo_max_rank_gib)

    gpus = allocated_gpus()
    model = gpu_model(gpus[0]["name"])
    counts = {int(x) for x in args.gpus.split(",")}
    cpus = len(os.sched_getaffinity(0))
    cases = [c for c in CASES.values() if c.gpu_model == model and c.gpus in counts and c.gpus <= len(gpus) and re.search(args.match, c.id)]
    print(f"{len(gpus)} GPUs, {cpus} CPUs, {len(cases)} cases", flush=True)
    failed, order = set(), 0
    for rep in range(1, args.reps + 1):
        for case in cases:
            done = f"{H}/results/{case.id}/rep{rep}.json"
            if os.path.exists(done) or case.id in failed:
                continue
            order += 1
            print(f"[{time.strftime('%H:%M:%S')}] {case.id} rep {rep}", flush=True)
            result = run_repeat(case, rep, gpus, cpus, order, args.timeout)
            if result["status"] == "ok":
                save(result, done)
                print(f"    {result['total_s']} s  {result['stages']}", flush=True)
            else:
                failed.add(case.id)
                save(result, done.replace(".json", ".failed.json"))
                print(f"    FAILED {result['exit_codes']}\n{result['log_tails'][0][-1500:]}", flush=True)

    if failed:
        raise SystemExit(f"{len(failed)} case(s) failed")


if __name__ == "__main__":
    main()
