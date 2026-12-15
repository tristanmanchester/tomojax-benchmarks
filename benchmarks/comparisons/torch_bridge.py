"""PyTorch bridge: gradient check against finite differences, and overhead against native JAX.

    torch_bridge.py grad       # parallel, laminography and cone at 48^3
    torch_bridge.py speed      # forward + backward of 0.5||Ax - y||^2 at 256^3 and 512^3

Gradient check: for L(x) = 0.5 ||A x - y||^2 the autograd gradient g is compared with the
central difference (L(x + h d) - L(x - h d)) / 2h along random directions d, in float64
accumulation of float32 operator outputs; the best agreement over h is reported with the
whole h ladder. The second check compares <A x, y> with <x, A^T y> where A^T y comes from
autograd's vector-Jacobian product.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

C = Path(os.environ["C"])
OUT = C / "results" / "torch"
OUT.mkdir(parents=True, exist_ok=True)
KINDS = os.environ.get("KINDS", "parallel,lamino,cone").split(",")
TAG = os.environ.get("TAG", "")


def geometry(kind: str, n: int, views: int):
    import tomojax as tj

    nz = n if kind != "lamino" else n // 4
    grid = tj.Grid(n, n, nz, 1.0, 1.0, 1.0)
    if kind == "parallel":
        det = tj.Detector(n, nz, 1.0, 1.0)
        return tj.ParallelGeometry(grid, det, np.linspace(0, 180, views, endpoint=False)), grid
    if kind == "lamino":
        det = tj.Detector(int(1.25 * n), int(0.875 * n), 1.0, 1.0)
        return tj.LaminographyGeometry(grid, det, np.linspace(0, 360, views, endpoint=False), tilt=30.0), grid
    det = tj.Detector(n, int(1.1 * n), 2.0, 2.0)
    return tj.ConeGeometry(grid, det, np.linspace(0, 360, views, endpoint=False), tj.ConeBeam(2.0 * n, 4.0 * n)), grid


def blob(grid, rng):
    z, y, x = np.mgrid[: grid.nz, : grid.ny, : grid.nx].astype(np.float32)
    v = np.zeros((grid.nz, grid.ny, grid.nx), np.float32)
    for _ in range(6):
        c = rng.uniform(0.3, 0.7, 3) * [grid.nz, grid.ny, grid.nx]
        s = rng.uniform(0.05, 0.15) * grid.nx
        v += np.exp(-(((z - c[0]) ** 2 + (y - c[1]) ** 2 + (x - c[2]) ** 2) / (2 * s * s))).astype(np.float32)
    return v


def grad() -> None:
    import torch

    from tomojax.torch import Projector

    rows = []
    for kind in KINDS:
        rng = np.random.default_rng(1)
        geo, grid = geometry(kind, 48, 64)
        P = Projector(geo)
        dev = torch.device("cuda")
        truth = torch.tensor(blob(grid, rng), device=dev)
        x0 = torch.tensor(blob(grid, np.random.default_rng(2)) * 0.8, device=dev)
        with torch.no_grad():
            y = P(truth)

        def loss(x):
            r = P(x) - y
            return 0.5 * (r.double() ** 2).sum()

        x = x0.clone().requires_grad_(True)
        L = loss(x)
        L.backward()
        g = x.grad.double()
        for trial in range(3):
            d = torch.tensor(np.random.default_rng(10 + trial).standard_normal(x0.shape).astype(np.float32), device=dev)
            d /= d.norm()
            analytic = float((g * d.double()).sum())
            ladder = []
            with torch.no_grad():
                for h in (1e-1, 3e-2, 1e-2, 3e-3, 1e-3):
                    fd = float((loss(x0 + h * d) - loss(x0 - h * d)) / (2 * h))
                    ladder.append({"h": h, "fd": fd, "rel": abs(fd - analytic) / abs(analytic)})
            best = min(ladder, key=lambda r: r["rel"])
            rows.append({"geometry": kind, "trial": trial, "analytic": analytic, "best_rel": best["rel"],
                         "best_h": best["h"], "ladder": ladder})
            print(rows[-1]["geometry"], trial, best, flush=True)
        # Adjoint through autograd: vjp of the projector is the transpose.
        xr = torch.rand(x0.shape, device=dev, requires_grad=True)
        yr = torch.rand(y.shape, device=dev)
        ax = P(xr)
        (aty,) = torch.autograd.grad(ax, xr, grad_outputs=yr)
        lhs = float((ax.double() * yr.double()).sum())
        rhs = float((xr.double() * aty.double()).sum())
        rows.append({"geometry": kind, "adjoint_mismatch": abs(lhs - rhs) / max(abs(lhs), abs(rhs))})
        print(rows[-1], flush=True)
    (OUT / f"grad{TAG}.json").write_text(json.dumps(rows, indent=1))


def speed() -> None:
    import jax
    import jax.numpy as jnp
    import torch

    import tomojax as tj
    from tomojax.torch import Projector

    rows = []
    sizes = [int(s) for s in os.environ.get("SIZES", "256,512").split(",")]
    for kind in KINDS:
        for n in sizes:
            views = n if kind != "lamino" else int(1.5 * n)
            geo, grid = geometry(kind, n, views)
            rng = np.random.default_rng(3)
            x_np = blob(grid, rng)
            jP = tj.Projector(geo)
            y_j = jax.block_until_ready(jP(jnp.asarray(x_np)))
            x_j = jnp.asarray(x_np * 0.9)

            @jax.jit
            def value_and_grad(x):
                return jax.value_and_grad(lambda v: 0.5 * jnp.sum((jP(v) - y_j) ** 2))(x)

            def native_pair(x):
                r = jP(x) - y_j
                return 0.5 * jnp.sum(r * r), jP.adjoint(r)

            tP = Projector(geo)
            dev = torch.device("cuda")
            y_t = torch.from_dlpack(y_j)
            x_t = torch.tensor(x_np * 0.9, device=dev)

            def torch_step():
                x = x_t.clone().requires_grad_(True)
                L = 0.5 * ((tP(x) - y_t) ** 2).sum()
                L.backward()
                torch.cuda.synchronize()
                return x.grad

            def jax_step():
                return jax.block_until_ready(value_and_grad(x_j))

            def jax_pair():
                return jax.block_until_ready(native_pair(x_j))

            res = {"geometry": kind, "n": n, "views": views, "volume": [grid.nz, grid.ny, grid.nx]}
            g_t = torch_step()
            g_j = jax_step()[1]
            res["grad_rel_diff_torch_vs_jax"] = float(
                np.linalg.norm(g_t.cpu().numpy() - np.asarray(g_j)) / np.linalg.norm(np.asarray(g_j))
            )
            for name, fn in (("torch_autograd", torch_step), ("jax_value_and_grad", jax_step),
                             ("jax_project_backproject", jax_pair)):
                fn()
                reps = []
                for _ in range(3):
                    t = time.perf_counter()
                    for _ in range(5):
                        fn()
                    reps.append((time.perf_counter() - t) / 5)
                res[name] = {"seconds_per_step": float(np.median(reps)), "repeats": reps}
            res["torch_overhead"] = res["torch_autograd"]["seconds_per_step"] / res["jax_value_and_grad"]["seconds_per_step"] - 1
            rows.append(res)
            print(json.dumps(res), flush=True)
            del jP, tP, y_t, x_t, y_j, x_j
            torch.cuda.empty_cache()
    (OUT / f"speed{TAG}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    {"grad": grad, "speed": speed}[sys.argv[1]]()
