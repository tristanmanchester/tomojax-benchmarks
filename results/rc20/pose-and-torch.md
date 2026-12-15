## Alignment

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

## PyTorch bridge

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
