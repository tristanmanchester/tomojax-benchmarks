# Additional numerical results

## Backprojector swap and long CGLS runs (rc6)

With ASTRA forward projection and scoring, the fitted residual at iteration 80 was 8.194 with ASTRA backprojection and 0.02743 with TomoJAX (299×). This mixed pair does not establish exact transposition.

The last two panels use each library’s native pair. TIGRE curves end at the last budget before a reported divergence stop. The JSON retains all requested budgets.

![CGLS residuals for both backprojectors and long native solves on a phantom and Walnut 1](cgls.png)
## Fourier response

The last entry of each error vector covers the full evaluation region. Edge widths are in pixels.

| Method | Clean relative L2 | Noisy relative L2 | Central / outer edge |
|---|---|---|---|
| Fourier | 0.42% | 17.08% | 1.04 / 1.11 |
| FBP | 0.35% | 11.60% | 1.36 / 1.37 |
| Fourier with FBP response | 0.40% | 11.46% | 1.36 / 1.40 |

## Simulated half-acquisition

Relative RMS on a 2,560-column detector with 128 columns of overlap. The wide scan has 5,120 columns. Dashes mark zero reference norm in air.

| Region | Half vs truth | Wide vs truth | Half vs wide |
|---|---|---|---|
| field | 11.50% | 11.54% | 16.10% |
| inner | 12.36% | 12.45% | 17.38% |
| extension | 11.07% | 11.08% | 15.46% |
| join | 9.77% | 11.42% | 14.83% |
| rim | 11.50% | 11.50% | 15.86% |
| outer_air | — | — | 141.60% |

Maximum absolute axis error in pixels. Each noisy setting has three draws.

| Overlap (px) | Noiseless | 65,535 photons | 8,192 photons |
|---|---|---|---|
| 3.5 | 0.879 | 8.810 | 11.462 |
| 7.5 | 0.311 | 2.566 | 7.852 |
| 15.5 | 0.110 | 0.697 | 3.844 |
| 31.5 | 0.045 | 0.175 | 0.605 |
| 63.5 | 0.026 | 0.113 | 0.534 |
| 127.5 | 0.010 | 0.073 | 0.501 |
| 255.5 | 0.009 | 0.029 | 0.070 |
| 511.5 | 0.004 | 0.008 | 0.133 |

## I13 scan 159815

Agreement with Savu on the saved mask, with Savu as reference. No detector data or reconstructed slices are included.

| Reconstruction | Relative L2 | Correlation | RMSE |
|---|---|---|---|
| Savu · ASTRA FBP | 0.0000 | 1.0000 | 0 |
| TomoJAX · FBP | 0.0426 | 0.9863 | 9.8468e-05 |
| TomoJAX · Fourier | 0.0760 | 0.9565 | 0.00017551 |

## CWI walnut collection

The median absolute height error of the 84 non-anchor orbits is 0.19 voxels at 0.1 mm per voxel. Two download failures preceded successful retries. All 42 specimens enter the medians, including Walnut 41.

| Orbit | Median error (voxels) | Maximum error (voxels) |
|---|---|---|
| 2 | 0.14 | 0.67 |
| 3 | 0.22 | 0.95 |

| Geometry | Median relative L2 | Walnut 41 |
|---|---|---|
| Original | 0.276 | 1.376 |
| Aligned | 0.160 | 1.416 |
| Calibrated | 0.157 | 1.415 |

![All 42 specimens with fitted heights and reconstruction errors including the Walnut 41 outlier](walnuts.png)
## Antikythera Mechanism Fragment A6

Public laboratory cone-beam scan (10.7910/DVN/UCXZWU, CC BY) reconstructed on one NVIDIA GeForce RTX 4070 Laptop GPU (8 GB) with TomoJAX 1.0.0 (25edfc769).

| Check | Result |
|---|---|
| Native 2,048³ out-of-core FDK (16 × 128-slice slabs) | 995.48 s (16.6 min); half-scan correlation 0.937 at depth 288 |
| 512³ CGLS (68 withheld views) | Rel. L2 0.2248 -> 0.1323 (16 iters) |
| 6-DOF alignment (296 withheld views, 20 native sections) | Edge error improved on 241/296 views; alternating-view corr. improved on 18/20 sections |

