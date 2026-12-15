# Environments

[replay.txt](replay.txt) pins the CPU analysis packages tested on Linux x86-64 with Python 3.12.15. Install them in a clean environment. They suffice for the [replay](../README.md#rebuild-the-tables-and-plots-on-cpu).

## Measured environments

The comparison workers ran in separate environments. The table records the versions used in the rc20 campaign. Each library has its own dependencies.

| Component | Recorded version or build |
|---|---|
| [TomoJAX](https://github.com/tristanmanchester/tomojax/tree/v1.0.0rc20) | 1.0.0rc20, commit `4fd1e966c3e345b4d30dc69ed5ae845f93820e29` |
| JAX / PyTorch | 0.12.1 / 2.14.1+cu126 |
| ASTRA / TIGRE / LEAP | 2.5.0 / 3.3.1 / `63c9544` |
| CIL / Algotom / TomoPy | 26.0.0 / 1.7.0 / 1.15.3 |
| tomocupy | 1.1.0 rebuilt for `sm_70` and `sm_120` |
| httomo / httomolibgpu | 3.3.2 / 6.0.1 |
| Nabu | 2026.1.3 |

The measured TomoJAX wheel had SHA-256 `a81c7087de49e071af43d4de4331b6998295f7d79ad383a6ee316b2098095977`. A local rebuild can have a different hash. The [centre generator](../datasets/centers/manifest.json) records its own versions.

K11 used V100S PCIe 32 GB or RTX PRO 6000 Blackwell Server Edition 96 GB cards with 40 CPU cores per allocation. Cone and laminography comparisons used a single V100S. The older [CGLS campaign](../results/rc6/) used a Blackwell card. See the run files for device counts, host memory, failure reasons and the execution order.

## Running workers

Use a compatible CUDA driver and the vendor libraries required by the workers. Place the matching TomoJAX checkout’s `bench/` directory on `PYTHONPATH` for the alignment and walnut helpers. Set `TOMOJAX_PYTHON` to the interpreter with that checkout installed. Use `ASTRA_PYTHON`, `TIGRE_PYTHON`, `LEAP_PYTHON`, `CIL_PYTHON`, `TOMOPY_PYTHON`, `TOMOCUPY_PYTHON`, `NABU_PYTHON`, `HTTOMO_PYTHON` and `TORCH_PYTHON` for separate installations.

The historical launchers relied on local modules and overlays. Supply any required CUDA paths, MPI executables, library paths or environment activation in the submission environment or a site wrapper. The template does not install software.
