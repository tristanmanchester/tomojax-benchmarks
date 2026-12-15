# TomoJAX 1.0.0rc20 at Diamond

Release commit `4fd1e966c`. Speed ratios divide the fastest other library’s measured time by the paired TomoJAX time. A ratio above one favors TomoJAX. Reconstruction error, axis error or pose error determines which speed comparisons support a claim at comparable quality. Timing ranges and individual runs accompany the summary.

## Parallel beam on K11 scan 52544

8,000 views, 2,160 detector rows and 2,560 columns at 0.54 µm. Reading the sample counts transfers 88.47 GB for the full scan and 10.49 GB for the central 256 rows. Float32 output occupies 56.62 and 6.71 GB. Timings start at process launch and end at the last durable output. Each job warmed its input files and interleaved three launches of each configuration on an exclusive node. Workers could use 40 CPU cores. The machines had V100S PCIe 32 GB or RTX PRO 6000 Blackwell Server Edition 96 GB cards.

TomoJAX and httomo read the beamline layout directly. ASTRA, CIL, LEAP, Nabu, TIGRE, TomoPy and tomocupy reused a row-chunked copy. The recorded cost to make that copy was 16.2 s reading and 79.8 s writing. Add 96.0 s for a fresh scan, plus 0.1 s for Nabu’s metadata wrapper. These are the preparation records for the reused file from 26 November.

| Region | GPUs | Fastest other (s) | Fastest paired TomoJAX (s) | TomoJAX meeting quality criteria (s) | Other / quality-matched TomoJAX | Result |
|---|---|---|---|---|---:|---|
| Full | 1 V100S | tomocupy fourierrec (Parzen) 101.6 | TomoJAX Fourier 50.94 | — | — | Quality trade-off |
| Full | 4 V100S | tomocupy fourierrec (Parzen) 50.46 | TomoJAX Fourier 45.95 | — | — | Quality trade-off |
| Full | 1 Blackwell | tomocupy fourierrec 64.94 | TomoJAX Fourier 17.96 | TomoJAX Fourier 17.96 | 3.62× [3.56–3.62] | ≥1.3× faster |
| Full | 8 Blackwell | tomocupy fourierrec (Parzen) 38.94 | TomoJAX Fourier 19.28 | — | — | Quality trade-off |
| 256 rows | 1 V100S | tomocupy fourierrec 23.38 | TomoJAX Fourier (ramp) 11.97 | TomoJAX Fourier 13.38 | 1.75× [1.36–1.78] | ≥1.3× faster |
| 256 rows | 4 V100S | tomocupy fourierrec (Parzen) 17.40 | TomoJAX Fourier (ramp) 12.81 | — | — | Quality trade-off |
| 256 rows | 1 Blackwell | tomocupy fourierrec 16.98 | TomoJAX Fourier (ramp) 5.91 | TomoJAX Fourier 6.34 | 2.68× [2.61–2.71] | ≥1.3× faster |
| 256 rows | 8 Blackwell | LEAP FBP 9.00 | TomoJAX Fourier (ramp) 7.77 | — | — | Quality trade-off |

Brackets show the range of the three within-repeat ratios. The classification uses the ratio of medians. The table takes the fastest complete competing configuration across the all-library job, chunk trials and filter trials, then considers only TomoJAX times from that same job. Both native and row-split modes were timed for multi-GPU TIGRE and LEAP. TomoPy gridrec uses 40 CPU cores. The original, uncalibrated TomoJAX NeXus CLI runs are retained in the raw records. The rankings use the Python worker with detector-axis column 1277.1174, using the same fitted axis as the other libraries. The raw input omits this field and the standalone CLI assumed column 1279.5.

The quality reference is an analytic 32-row phantom with the scan’s width, angles, axis, 20,000-photon noise and disks down to a 3 px radius. Registration accounts for output orientation and pixel-grid origins. A fitted gain accounts for attenuation units. For this comparison, TomoJAX must have relative L2 error and uniform-material noise no more than 2% above the competitor, an edge at least as sharp at the measured 0.25 px sampling, and absolute small-disk contrast error at most 0.02 above the competitor. These descriptive thresholds were applied during analysis. A one-bin loss of measured resolution disqualifies a setting even if it lowers noise. The real scan has no voxel truth. [Full timing ranges, method settings and quality metrics](speed-tables.md) · [Timings and memory per configuration](speed.json)

### Real-slice agreement

The workers read physical detector row 1080 from the written volumes. The tomocupy worker follows its HDF5 virtual mappings past chunk padding. The httomo worker identifies the row dimension from the output shape. The table shows correlation with calibrated TomoJAX FBP on four held-out 256² patches after fitting a translation on four different patches. The high/low amplitude ratio measures relative response at 0.30–0.48 versus 0.02–0.10 cycles/pixel. Attenuation scale, native-grid correlations, fixed grid corrections and pairwise comparisons are in the records. [All real-slice checks](harness/agreement.json)

| Method | Native correlation | Shifted correlation | Fitted Δrow, Δcolumn (px) | High/low amplitude |
| --- | ---: | ---: | --- | ---: |
| TomoJAX Fourier | 0.98142 | 0.98141 | 0.003, -0.001 | 1.6491 |
| TomoJAX Fourier (ramp) | 0.99378 | 0.99378 | 0.003, -0.0 | 0.9535 |
| tomocupy fourierrec | 0.938 | 0.98471 | 0.503, -0.502 | 1.662 |
| tomocupy linerec | 0.95788 | 0.99031 | 0.567, -0.502 | 0.9968 |
| httomo LPRec | 0.93764 | 0.98471 | -0.496, -0.502 | 1.6623 |
| httomo FBP | 0.99846 | 0.99846 | -0.0, -0.001 | 0.7693 |
| TomoPy gridrec (40 CPU cores) | 0.93814 | 0.98471 | 0.503, -0.502 | 1.6614 |
| ASTRA FBP | 0.99992 | 0.99992 | -0.0, -0.001 | 0.999 |
| LEAP FBP | 0.99845 | 0.99845 | -0.0, -0.001 | 0.7693 |

Comparing httomo LPRec directly with tomocupy fourierrec gives correlation 0.99989 after the independently determined grid shifts, and rounds to 1.00000 after 5 × 5 averaging.

Across 65 tuned and baseline slice pairs, the largest relative L2 difference was 0.00898 (k11-52544-full-tomocupy-fourierrec-pipeline-nsino16-1xv100s). [Chunk checks](tuning/chunk-agreement.json) · [Filter checks](filters/agreement.json)

The full eight-card httomo LPRec job reported CUFFT_INTERNAL_ERROR in the original configuration. The chunk trial used a 14 GiB memory budget per rank. Some larger tomocupy chunks also exceeded card memory. Tomocupy LPRec rejected the recorded K11 angles. Its uniform-angle check infers 8,110 views from the first 0.022195° step, but the file contains 8,000. We kept the recorded geometry and report no time for this method. The httomo LPRec timings use its own implementation. [Failed launches and successful retries](failed-cases.md)

### When the fastest method has a different quality profile

The Parzen window lowers noise and broadens the edge. For the rows marked as a quality trade-off above, the table below gives the fastest competing configuration for which a TomoJAX run in the same job met all four quality criteria. The fastest overall result stays in the first table.

| Region | GPUs | Fastest comparable other (s) | Paired TomoJAX (s) | Other / TomoJAX, repeat range | Job |
| --- | --- | --- | --- | ---: | --- |
| Full | 1 V100S | tomocupy fourierrec 103.9 | TomoJAX Fourier 50.94 | 2.04× [1.94–2.12] | job-043 |
| Full | 4 V100S | tomocupy fourierrec 50.71 | TomoJAX Fourier 45.95 | 1.10× [1.03–1.10] | job-043 |
| Full | 8 Blackwell | tomocupy fourierrec 39.34 | TomoJAX Fourier 19.29 | 2.04× [2.03–2.04] | job-044 |
| 256 rows | 4 V100S | tomocupy fourierrec 17.62 | TomoJAX Fourier 13.07 | 1.35× [1.31–1.39] | job-043 |
| 256 rows | 8 Blackwell | TIGRE FBP 9.21 | TomoJAX Fourier (ramp) 7.77 | 1.19× [0.98–1.28] | job-036 |

## Cone beam and laminography

| Scan | Method, state | TomoJAX (s) | Fastest other (s) | Error, TomoJAX / other or common target | Other / TomoJAX | Result |
| --- | --- | --- | --- | --- | --- | --- |
| Cone 512³ | FDK warm | 0.63 | TIGRE 0.76 | 0.1426 / 0.1426 | 1.20× | faster, <1.3× |
| Cone 512³ | FDK cold | 3.49 | TIGRE 0.87 | 0.1426 / 0.1426 | 0.25× | slower |
| Cone 512³ | CGLS | 17.65 | ASTRA 21.92 | 0.0748 | 1.24× | faster, <1.3× |
| Cone 512³ | SIRT | 71.13 | ASTRA, Relaxation 1.75 82.65 | 0.0609 | 1.16× | faster, <1.3× |
| Cone 512³ | FISTA | 40.15 | TIGRE 399.4 | 0.0639 | 9.95× | ≥1.3× faster |
| Cone 1024³ | FDK warm | 5.62 | TIGRE 7.50 | 0.1902 / 0.1902 | 1.33× | ≥1.3× faster |
| Cone 1024³ | FDK cold | 8.34 | TIGRE 7.72 | 0.1902 / 0.1902 | 0.93× | slower |
| Cone 1024³ | CGLS | 290.2 | ASTRA 365.4 | 0.0686 | 1.26× | faster, <1.3× |
| Cone 1024³ | SIRT | 289.4 | ASTRA, Relaxation 1.75 359.1 | 0.1257 | 1.24× | faster, <1.3× |
| Walnut 1, three orbits | FDK warm | 1.46 | LEAP 3.01 | 0.0867 / 0.0864 | 2.06× | ≥1.3× faster |
| Walnut 1, three orbits | FDK cold | 4.49 | LEAP 3.12 | 0.0867 / 0.0864 | 0.70× | slower |
| Walnut 1, three orbits | CGLS | 58.18 | ASTRA 87.38 | 0.0500 | 1.50× | ≥1.3× faster |
| Walnut 1, three orbits | SIRT | 206.9 | ASTRA, Relaxation 1.75 194.8 | 0.1238 | 0.94× | slower |
| Laminography 512 × 512 × 128 | FBP | 0.37 | — | 0.7114 | — | No matched analytic comparator |
| Laminography 512 × 512 × 128 | CGLS | 11.50 | ASTRA 15.32 | 0.3203 | 1.33× | ≥1.3× faster |
| Laminography 512 × 512 × 128 | SIRT | 179.8 | ASTRA, Relaxation 1.75 171.7 | 0.2542 | 0.95× | slower |
| Laminography 1024 × 1024 × 256 | FBP | 4.65 | — | 0.7126 | — | No matched analytic comparator |
| Laminography 1024 × 1024 × 256 | CGLS | 166.7 | ASTRA 233.9 | 0.3206 | 1.40× | ≥1.3× faster |
| Laminography 1024 × 1024 × 256 | SIRT | 352.6 | ASTRA, Relaxation 1.75 565.9 | 0.3373 | 1.61× | ≥1.3× faster |

One V100S per solve. Input layout preparation and error scoring were outside the timer. FDK includes the first call of each fresh process and subsequent warm calls. The analytic comparison uses a 2% relative-error tolerance. LEAP can have a lower FDK error even where another library finishes first. Relative L2 on the analytic cone and tilted plate is measured inside the field of view. Views come from independent ellipsoid chord integrals, with 2 × 2 subrays, 10,000 incident photons, and a 3³-subsample voxel truth. For the real 501³ walnut the reference is the authors’ all-view AGD reconstruction, scored inside the material mask. The authors used ASTRA in constructing this reference, which can favor its discretization. All three source heights are retained. The known-vector multi-orbit geometry supports fewer FDK implementations. ASTRA supplies a matching forward/backprojector for the tilted geometry and has no corresponding analytic laminography FBP.

For CGLS and SIRT we measure both fixed iteration budgets and the time to a common error. Each budget starts from zero after a one-iteration warm-up. For each library, take the lowest measured error over all of its settings. The common target is the largest of those minima. Times between measured budgets are interpolations in log error and elapsed seconds. A crossing at the first measured budget above one iteration gives only an upper bound. Reconstructions on the convergence curves used one solve per point. Peak device memory is sampled in a separate process every 10 ms and includes the library’s CUDA context. The detailed tables also show the tightest error reached by TomoJAX and any competitor, the number of timing repeats, each library’s lowest sampled error, default-stop results, forward checks and signed adjoint probes. [Time, memory and error tables](comparison-tables.md) · [Convergence figures](figures/)

SIRT uses a nonnegative volume. ASTRA’s Relaxation, TIGRE’s lmbda and CIL’s relaxation were tested both at their default of 1 and at 1.75, TomoJAX’s plain-SIRT default. LEAP uses fixed relaxation 0.9. Explicit iteration budgets and default stopping are scored separately.

### Default stopping on the noisy cone scans

On Cone 512³, TomoJAX’s held-out prediction rule stopped CGLS after 38 iterations with 0.07260 relative error. The fixed 20-iteration solve gave 0.07442.

On Cone 1024³, TomoJAX’s held-out prediction rule stopped CGLS after 40 iterations with 0.06887 relative error. The fixed 20-iteration solve gave 0.06863.

Plain SIRT completed 50 iterations on a single 32 GiB V100S in 712.9 s with 0.07488 relative error. The default accelerated SIRT stopped after 39 iterations at 0.05185 in 1316.7 s cold. The previous release measurements reported an allocation failure on the plain solve and late default CGLS stops on both cone scans.

### Where another reconstruction has lower error

This table lists tested configurations where another library’s minimum relative error is more than 2% below TomoJAX’s on the same scan and method. The minima for the iterative methods are over the sampled from-zero convergence budgets. Default-stop outcomes are listed separately in the detailed tables.

| Scan | Method | TomoJAX error | Lowest competing error | Competing library or setting |
| --- | --- | ---: | ---: | --- |
| Cone 512³ | FDK | 0.1426 | 0.1231 | LEAP |
| Cone 512³ | CGLS | 0.0744 | 0.0708 | TIGRE |
| Cone 512³ | SIRT | 0.0559 | 0.0537 | LEAP (fixed 0.9) |
| Cone 1024³ | FDK | 0.1902 | 0.1603 | LEAP |
| Cone 1024³ | CGLS | 0.0686 | 0.0667 | LEAP |
| Walnut 1, three orbits | CGLS | 0.0500 | 0.0326 | ASTRA |

## TV regularization

| Scan | TomoJAX auto weight, 100 iterations (error) | Best factor, error | Default stop, iterations and error | External comparison |
| --- | --- | --- | --- | --- |
| par512 | 3.89e-06, 0.0270 | 2×, 0.0235 | 200.0, 0.0262 | TomoJAX weight sweep only |
| lamino512 | 1.74e-06, 0.2400 | 10×, 0.2165 | 200.0, 0.2365 | TomoJAX weight sweep only |
| cone512 | 1.55e-06, 0.0193 | 2×, 0.0164 | 200.0, 0.0189 | TIGRE and CIL, equal-error row above |
| walnut-sparse20 | 2.17e-06, 0.0645 | 2×, 0.0635 | 200.0, 0.0650 | TomoJAX weight sweep only |

Each weight is expressed in the library’s own objective units. The cone weight sweeps give CIL 50 iterations and TIGRE and TomoJAX 100. Separate runs at multiple budgets compare time at equal error. CIL’s GPU TV plugin requires glibc 2.29. The installed Diamond module used its GPU projector and CPU TV proximal step. [Weight and iteration sweeps](comparison-tables.md)

## Rotation center

| Case | TomoJAX default (s) | Fastest other (s) | Within 1 px, TomoJAX / other | Median error (px), TomoJAX / other | Other / TomoJAX | Result |
| --- | --- | --- | --- | --- | --- | --- |
| Held-out synthetic scans | 0.30 | Algotom default, ten cores 0.82 | 119 / 9 of 120 | 0.029 / 193.258 | 2.68× | ≥1.3× faster |
| Held-out real crops | 0.57 | Algotom default, ten cores 19.25 | 95 / 32 of 96 | 0.031 / 61.875 | 33.65× | ≥1.3× faster |
| Stress suite, detector defects | 0.09 | Algotom default 0.20 | 71 / 3 of 80 | 0.317 / 74.589 | 2.27× | ≥1.3× faster |
| Stress suite, clean | 0.08 | Algotom default 0.20 | 80 / 18 of 80 | 0.009 / 85.434 | 2.40× | ≥1.3× faster |
| DIAD uncropped vs opposite views | 2.88 | Algotom default 20.99 | 22 / 19 of 22 | 0.019 / 0.258 | 7.28× | ≥1.3× faster |
| DIAD cropped | 0.95 | Algotom default 19.47 | 44 / 41 of 44 | 0.012 / 0.250 | 20.49× | ≥1.3× faster |

Center times exclude projection loading. On the frozen set, TomoJAX used the direct and joint fits. Algotom and TomoPy used their default Vo search and half-widths of 0.46 and 0.30 times the detector width. The 0.30 choice came after the original study. Each case evaluated all three libraries on the same node in one job. Three partial shards and the first stress/DIAD job were rerun after TomoPy’s multiprocessing manager exceeded the Unix socket path limit. The launcher used a shorter path to the same scratch directory. A later shard reached its eight-hour limit after 28 of 30 complete comparisons. Its two remaining cases (`k11-52625:284:103` and `aps-2bm:0:0`) repeated all three libraries in job job-023. [Receipts at the time limit](comparisons/json/heldout-initial/). The clean-render controls also test narrower, wider and truth-centered search windows. The held-out trials gave each Vo implementation all ten cores and also timed Algotom with four and TomoPy with two, as in the original comparison. Synthetic error is against the planted axis. The 96 held-out crop errors are differences from each method’s own uncropped estimate. This tests shift consistency. Opposite views provide an independent reference for the 22 DIAD bands. The timing classification requires at least as many results within one pixel and a median error no more than 0.05 px larger. Individual searches, worst errors, failures and subsets within each default search window are reported separately. [Held-out results](heldout.md) · [Stress and DIAD results](center.md) · [Paired center job and 51 command exits](jobs/center-pair.json) · [Frozen manifest](../../datasets/centers/manifest.json)

The direct center fit was within 1 px on 119/120 synthetic scans and 95/96 real crops. The joint fit reached 106/120 and 63/96. On `analytic-09`, with planted displacement -448.742 px, the direct fit returned -448.751 px and the joint fit -503.431 px. To reproduce, run `heldout_run.py tomojax 1/8` with an empty result directory and compare the two fits for `analytic-09`. [Recorded fits](comparisons/json/heldout-paired/tomojax-s1.json)

On I13 159815, the full-height fit (detector rows 300–1860, binned by eight vertically) gave +119.204 px in 27.48 s cold and 24.15 s warm. Savu records +120.0 px, a difference of -0.796 px. The previous measurement reported a fit about 3 px from Savu. The Vo measurements use separate narrow bands. [Full-height fit and opposed pairs](comparisons/json/centre/i13-full-height.json)

## Alignment and automatic differentiation

### Pose recovery

Times start with the scan decoded. Each native-pitch fit ran in a fresh process on one V100S. The three-orbit walnut fit ran three times in one process.

| Fit | Median time (s), range | Landmark RMS (px) | Worst view (px) | Image relative L2 |
|---|---:|---:|---:|---:|
| parallel | 437.9 (433.9–469.3) | 0.3746 | 1.442 | 0.01364 |
| lamino | 733.3 (731.4–755.9) | 0.4657 | 1.321 | 0.8754 |
| cone | 213.5 (212.7–239.8) | 0.3132 | 1.43 | 0.01288 |
| sphere | 569.0 (568.2–592.2) | — | — | — |

On the K11 ruby sphere the fitted tilt was -35.1943° and the center correction was 2.8930 native pixels. The independent track gave −35.3102° and +2.659 px.

On FIPS Walnut 1 the first fit took 313.0 s and the median of two warm fits was 291.9 s. With orbit 1 fixed the recovered heights were -0.385 and -0.753 mm, against -0.397 and -0.794 mm in the authors’ corrected geometry.

### Translation-only twin

The 720-view, 256 × 256 twin has known per-view drift, slips and jitter. Times cover alignment in TomoJAX on one V100S or TomoPy on 20 CPU cores, within the same allocation. Both signs of the TomoPy shifts were scored and the lower landmark RMS is shown.

| Method | Seconds | RMS (px) | Worst view (px) |
|---|---:|---:|---:|
| Declared poses | — | 3.5323 | 5.7923 |
| TomoJAX | 36.0 warm (39.1 cold) | 0.0246 | 0.0818 |
| TomoPy joint-default | 302.3 (n=3) | 1.8859 | 3.1068 |
| TomoPy joint-demo | 3169.3 (n=1) | 1.2821 | 1.8971 |
| TomoPy seq-default | 304.8 (n=3) | 3.5319 | 5.7921 |

### PyTorch bridge

TomoJAX rc20, JAX 0.12.1 and PyTorch 2.14.1+cu126 on one V100S. Grid-resident loss and gradient, median of three five-call means after warm-up.

| Geometry | Volume | Views | Torch autograd (ms) | JAX autodiff (ms) | Explicit JAX pair (ms) | Relative gradient difference |
|---|---|---:|---:|---:|---:|---:|
| parallel | 256 × 256 × 256 | 256 | 20.9 | 17.3 | 19.1 | 3.3e-07 |
| parallel | 512 × 512 × 512 | 512 | 278.7 | 256.4 | 276.5 | 1.5e-07 |
| lamino | 64 × 256 × 256 | 384 | 36.2 | 33.4 | 36.8 | 5.2e-07 |
| lamino | 128 × 512 × 512 | 768 | 504.8 | 472.0 | 507.0 | 7.3e-07 |
| cone | 256 × 256 × 256 | 256 | 57.9 | 59.5 | 58.8 | 7.2e-08 |
| cone | 512 × 512 × 512 | 512 | 860.0 | 891.2 | 866.9 | 9.1e-08 |

On the 48³ gradient check, the three columns of directional errors use the best central-difference step from 0.1 to 0.001 for each direction.

| Geometry | Directional derivative relative errors | Adjoint mismatch |
|---|---|---:|
| parallel | 0.00028, 2.7e-05, 1.1e-05 | 6.7e-10 |
| lamino | 0.00024, 0.00092, 1.7e-05 | 3.7e-11 |
| cone | 0.0002, 4.8e-05, 3.8e-05 | 2.3e-10 |

On the translation twin the fastest other method was TomoPy joint-default, 302.3 s and 1.886 px RMS, against TomoJAX’s 35.97 s warm and 0.025 px RMS (8.40×).

On the parallel and cone pose twins, rc20 reduced landmark RMS to 0.375 and 0.313 px, respectively, compared with 1.56 and 1.22 px in the earlier rc18 comparison. The native rotation/tilt fits, ruby track and orbit heights have accuracy references but no timed external fitter for the same pose model. The six autograd cases compare PyTorch and JAX calls into the same TomoJAX projection kernels. The JAX autodiff path is faster on both parallel and both laminography sizes. The PyTorch path is faster on the two cone sizes, by less than 1.3×. These rows measure framework overhead.

## Reproduction

The parallel-beam job records retain the pseudonymous job and node labels, repeat order, device count, library versions, input warm-up, worker routes and memory. The rc20 wheel SHA-256 was `a81c7087de49e071af43d4de4331b6998295f7d79ad383a6ee316b2098095977`. Tomocupy 1.1.0 was rebuilt for sm_70 and sm_120. The comparison workers use ASTRA 2.5.0, TIGRE 3.3.1, LEAP 63c9544, CIL 26.0.0, Algotom 1.7.0 and TomoPy 1.15.3. The parallel-beam jobs also tested httomo 3.3.2 with httomolibgpu 6.0.1 and Nabu 2026.1.3. CIL’s cone backend comes from its own module. The frozen held-out manifest SHA-256 was `6a04b832882482184c28702a85675803b76580a37694808dcec603975f52daa7`. [Worker sources](../../benchmarks/k11/) · [Environments](../../environments/) · [Comparison workers](../../benchmarks/comparisons/) · [Iteration plans](comparisons/scripts/)

To regenerate the tables, run the following in this directory with NumPy and Matplotlib installed. Figures use the noninteractive backend.

```sh
python summarize.py > speed-tables.md
python failure_table.py > failed-cases.md
python comparisons/scripts/report20.py comparisons/json figures > comparison-tables.md
python comparisons/scripts/center_summary.py
python comparisons/scripts/centre_report.py comparisons/json ../../datasets/centers/centers.csv figures/center.png > center.md
python comparisons/scripts/heldout_report.py comparisons/json ../../datasets/centers/manifest.json figures/heldout.png > heldout.md
python comparisons/scripts/translation_summary.py
python comparisons/scripts/pose_and_torch.py > pose-and-torch.md
python write_report.py > report.md
python check_results.py
```
