# Run new measurements

These drivers describe how the results were obtained. To inspect the published numbers on a laptop, use the [CPU replay](../README.md#rebuild-the-tables-and-plots-on-cpu). Fresh GPU jobs also require [library environments](../environments/README.md) and the [input data](../datasets/README.md).

## Inspect a plan

Run from the repository root. Set `W` to a dedicated scratch directory on the compute nodes. The original workers reuse intermediate files and replace per-case outputs. Start a new directory for each campaign.

```sh
export W="$PWD/scratch"
export C="$W/agents/remeasure/comparisons"
export NEXUS="$W/nexus"
DRY_RUN=1 bash benchmarks/run.slurm c512
DRY_RUN=1 SLURM_ARRAY_TASK_ID=0 bash benchmarks/run.slurm heldout
```

The [Slurm template](run.slurm) prints commands in dry-run mode. Each [plan](../results/rc20/comparisons/scripts/) fixes the library order, iteration budgets, weights and repetitions. For example, `c512` selects `plan-c512.txt`. Run the entire plan within one allocation to keep libraries paired. Adapt memory, wall time and GPU requests to your cluster.

## Start with a synthetic cone

Once the TomoJAX and CuPy environment can see a GPU, generate the small phantom and exercise the comparison workers. The smoke plan includes ASTRA, TIGRE, LEAP and CIL.

```sh
python benchmarks/comparisons/cases.py cone128
bash benchmarks/run.slurm smoke
```

For the larger study, generate the required cases with [cases.py](comparisons/cases.py), then submit the matching plans. For example, with the `cone512` input already generated, run `sbatch benchmarks/run.slurm c512` and `sbatch benchmarks/run.slurm c512curve`. The second job measures equal-error curves. Outputs go to `$C/results`. The reports use an archived copy under `results/rc20/comparisons/json`.

## Other campaigns

- **K11.** [cases.py](k11/cases.py) lists the available configurations. For a full-volume, single-GPU pair use `sbatch --exclusive --cpus-per-task=40 --mem=0 benchmarks/run.slurm k11 --gpus 1 --match '^k11-52544-full-(tomojax-fourier|tomocupy-fourierrec)-pipeline-1x'`. Use separate `HARNESS_ROOT` directories for the baseline, chunk and filter series. [quality.py](k11/quality.py), [agree.py](k11/agree.py) and [check_chunks.py](k11/check_chunks.py) score retained outputs. The CPU replay starts from their recorded scores.
- **Centre finding.** Prepare the held-out arrays in the manifest layout and set `HELDOUT` to the directory containing `manifest.json`. Run `sbatch --array=0-7 benchmarks/run.slurm heldout`. Each allocation runs all three libraries on the same shard. Use the paired centre plan separately for the stress and beamline controls.
- **Alignment.** Use `sbatch --mem=170G --time=12:00:00 benchmarks/run.slurm pose` for the three synthetic pose cases and the native ruby scan. The `align-translation` plan compares translation fits with TomoPy. The `torch` plan measures framework overhead.
- **Older CGLS runs.** Use the [rc6 bench helpers](https://github.com/tristanmanchester/tomojax/tree/v1.0.0rc6/bench) and [cone drivers](astra-cone/). Run the walnut case before the full-size ellipsoid so that `$W/astra-cone/full/walnut-bin2.npz` contains the calibrated geometry. The rc20 Walnut 1 worker also consumes this cache.
- **Response and overlap.** The [disk driver](astra-fourier/response_phantom.py) takes an output directory and `--size 2560 --views 8000 --photons 50000 --seed 851`. For [half-acquisition](half-acquisition/), run `native.py DIR simulate`, `native.py DIR reconstruct`, `field_errors.py DIR DIR/native-field-errors.json` and `overlap.py DIR` in order.
- **Real scans.** In an editable checkout of [f7ca19542](https://github.com/tristanmanchester/tomojax/tree/f7ca19542e5504d0e73b249a53881286045864a0), set `DATA` and `OUTPUT` to absolute directories. Run `python benchmarks/real/real_scans.py i13 fbp --stride 1 --filter shepp-logan` from this repository. Pass the Savu HDF5 and resulting NPY to [i13_score.py](real/i13_score.py).

Fresh jobs write local paths and worker diagnostics. Review their contents before sharing. Timings depend on hardware, storage, software builds and input caches.
