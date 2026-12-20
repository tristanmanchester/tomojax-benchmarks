# TomoJAX benchmarks

Recompute the numerical comparisons in the TomoJAX 1.0 paper from the saved runs. The main campaign measured [TomoJAX 1.0.0rc20](https://github.com/tristanmanchester/tomojax/tree/4fd1e966c3e345b4d30dc69ed5ae845f93820e29). Earlier experiments have [separate provenance](PROVENANCE.md).

[Read the report](results/rc20/report.md) · [Find a paper result](figures/README.md) · [Check the data sources](datasets/README.md) · [Run a new measurement](benchmarks/README.md)

## Rebuild the tables and plots on CPU

From the repository root on Linux with Bash, Python 3.12 and [uv](https://docs.astral.sh/uv/), run

```sh
uv venv --python 3.12
uv pip install -r environments/replay.txt
.venv/bin/python reproduce/check.py
```

The replay needs no GPU, scheduler, TomoJAX installation or scan downloads. It checks [SHA-256 digests](SHA256SUMS), regenerates the seeded synthetic scan plan and rebuilds the results in a temporary directory. It compares Markdown byte for byte and derived JSON by value, then decodes the plots. Font rendering can vary. The rebuilt files land in `build/results/`. The original measurements stay untouched.

For a quick audit using only the Python standard library, run `python3 results/rc20/check_results.py`. It checks the iteration plans, paired launches, held-out cases and expected failures against the stored results.

## How to read the timings

![Full-volume K11 timings for nine libraries, with the three-launch ranges and phantom errors for each method](results/rc20/figures/speed-comparison.png)

The fastest setting can change image quality. On K11 the Parzen window reduced noise and widened a phantom edge from 1.25 to 5.75 pixels. The [report](results/rc20/report.md) gives both the fastest overall times and the fastest comparisons that meet all four quality criteria. Speed ratios divide the other library’s time by TomoJAX’s time. Values below one favour the other library.

- [K11 runs](results/rc20/speed-tables.md) include file access and durable output. Where a library needed row-chunked input, preparing a fresh scan took another 96 seconds.
- [Cone beam and laminography](results/rc20/comparison-tables.md) separate first calls, warm calls and time to a common error. TomoJAX lost all three first-call FDK comparisons.
- [Centre finding](results/rc20/heldout.md) separates planted axes from known crop shifts. [Alignment and autograd](results/rc20/pose-and-torch.md) pair timings with errors.
- [Failed launches](results/rc20/failed-cases.md) include unsuccessful settings and retries. [Additional experiments](results/supplement/README.md) cover long CGLS runs, Fourier response, half-acquisition, I13, all 42 CWI walnuts and the Antikythera Mechanism Fragment A6 case study.

## Citation and reuse

Cite [this collection](CITATION.cff) with the exact commit you used. Cite the [software](https://github.com/tristanmanchester/tomojax/blob/v1.0.0/CITATION.cff) and the original datasets separately. The code is available under [GPL-3.0-only](LICENSE). Upstream software and input datasets retain their own terms.
