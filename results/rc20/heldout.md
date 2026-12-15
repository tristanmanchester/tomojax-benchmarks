
#### Held-out synthetic scans (120; truth known)

| Method | Median abs. error (px) | 90th pct. | Worst | Within 1 px | Within 5 px | Failed | Median time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| TomoJAX, default (direct fit) | 0.03 | 0.2 | 2.0 | 119 | 120 | 0 | 0.30 |
| TomoJAX, `method="joint"` | 0.03 | 1.4 | 54.7 | 106 | 114 | 0 | 10.42 |
| Algotom Vo, default search | 193.26 | 498.1 | 1020.0 | 9 | 13 | 0 | 1.56 |
| Algotom Vo, ±0.46 n search | 419.13 | 921.4 | 1804.2 | 14 | 14 | 0 | 5.86 |
| TomoPy Vo, default search | 219.69 | 489.7 | 936.8 | 15 | 16 | 0 | 6.90 |
| TomoPy Vo, ±0.46 n search | 410.24 | 919.6 | 1804.8 | 15 | 15 | 0 | 39.39 |
| Algotom Vo, ±0.30 n search | 332.67 | 943.3 | 1452.2 | 35 | 37 | 0 | 4.27 |
| TomoPy Vo, ±0.30 n search | 335.27 | 943.3 | 1470.6 | 34 | 36 | 0 | 26.48 |
| Algotom Vo, default search, ten cores | 193.26 | 498.1 | 1020.0 | 9 | 13 | 0 | 0.82 |
| Algotom Vo, ±0.46 n search, ten cores | 419.13 | 921.4 | 1804.2 | 14 | 14 | 0 | 2.97 |
| TomoPy Vo, default search, ten cores | 219.69 | 489.7 | 936.8 | 15 | 16 | 0 | 2.20 |
| TomoPy Vo, ±0.46 n search, ten cores | 410.24 | 919.6 | 1804.8 | 15 | 15 | 0 | 11.09 |
| Algotom Vo, ±0.30 n search, ten cores | 332.67 | 943.3 | 1452.2 | 35 | 37 | 0 | 2.18 |
| TomoPy Vo, ±0.30 n search, ten cores | 335.27 | 943.3 | 1470.6 | 34 | 36 | 0 | 8.00 |

Default Vo searches scored only on the scans whose true axis lies inside the search window (Algotom: columns n/2 ± n/16; TomoPy: n/2 ± 50 px):

| Method | Scans inside | Median abs. error (px) | 90th pct. | Worst | Within 1 px | Within 5 px | Failed | TomoJAX on the same scans (median, worst) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Algotom Vo, default search | 11 | 0.17 | 2.9 | 15.6 | 8 | 10 | 0 | 0.08, 1.96 |
| TomoPy Vo, default search | 12 | 0.16 | 0.3 | 15.6 | 11 | 11 | 0 | 0.05, 0.63 |

algotom: 11 of 120 true axes inside the default window; the other 109 lie 0.067–0.448 of the detector width from the middle.

tomopy: 12 of 120 true axes inside the default window; the other 108 lie 0.027–0.448 of the detector width from the middle.

Median absolute error (px) by subset; in brackets, scans within 1 px.

| Subset | Scans | TomoJAX, default (direct fit) | TomoJAX, `method="joint"` | Algotom Vo, default search | Algotom Vo, ±0.46 n search | TomoPy Vo, default search | TomoPy Vo, ±0.46 n search | Algotom Vo, ±0.30 n search | TomoPy Vo, ±0.30 n search |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| model: analytic | 24 | 0.04 (24) | 0.02 (21) | 187.23 (1) | 414.26 (4) | 232.51 (2) | 413.01 (3) | 335.89 (6) | 458.60 (4) |
| model: astra | 24 | 0.02 (23) | 0.04 (22) | 243.16 (1) | 416.23 (2) | 195.77 (3) | 380.00 (2) | 366.51 (7) | 325.98 (8) |
| model: gvxr | 24 | 0.04 (24) | 0.06 (22) | 206.30 (2) | 501.15 (2) | 218.97 (2) | 432.35 (2) | 321.12 (7) | 357.10 (6) |
| model: tigre | 24 | 0.01 (24) | 0.04 (20) | 144.00 (3) | 408.50 (4) | 147.12 (6) | 366.50 (5) | 241.88 (10) | 219.25 (11) |
| model: tomojax | 24 | 0.02 (24) | 0.02 (21) | 249.22 (2) | 431.38 (2) | 258.22 (2) | 451.31 (3) | 359.44 (5) | 358.31 (5) |
| object inside the field | 99 | 0.02 (99) | 0.02 (92) | 242.51 (8) | 417.75 (8) | 246.25 (13) | 405.88 (9) | 351.01 (24) | 362.00 (24) |
| object wider than the field | 21 | 0.05 (20) | 0.49 (14) | 87.00 (1) | 442.00 (6) | 130.53 (2) | 415.75 (6) | 0.75 (11) | 1.02 (10) |
| Axis-offset magnitude ≤ n/16 | 11 | 0.08 (10) | 0.15 (9) | 0.17 (8) | 244.08 (2) | 0.25 (8) | 254.42 (1) | 0.17 (8) | 0.25 (8) |
| Axis-offset magnitude > n/16 | 109 | 0.02 (109) | 0.03 (97) | 241.80 (1) | 442.00 (12) | 251.30 (7) | 414.59 (14) | 362.00 (27) | 366.50 (26) |

Truth check: on the 99 untruncated scans the clean data's centre-of-mass sinusoid puts the axis within 1.102 px of the planted value (median 0.0001 px).

#### Setup check: the same scans rendered without noise, flats or rings

| Method | Subset | Scans | Median abs. error (px) | Worst | Within 1 px |
|---|---|---:|---:|---:|---:|
| TomoJAX, default (direct fit) | inside the default window, object in the field | 99 | 0.01 | 4.2 | 97 |
| TomoJAX, default (direct fit) | Axis-offset magnitude ≤ 0.1 n, object in the field | 16 | 0.00 | 0.1 | 16 |
| TomoJAX, default (direct fit) | all | 120 | 0.01 | 4.2 | 117 |
| Algotom Vo, default search | inside the default window, object in the field | 7 | 0.04 | 0.2 | 7 |
| Algotom Vo, default search | Axis-offset magnitude ≤ 0.1 n, object in the field | 16 | 0.63 | 42.9 | 8 |
| Algotom Vo, default search | all | 120 | 182.94 | 1010.5 | 11 |
| Algotom Vo, ±0.46 n search | inside the default window, object in the field | 7 | 223.33 | 377.8 | 3 |
| Algotom Vo, ±0.46 n search | Axis-offset magnitude ≤ 0.1 n, object in the field | 16 | 265.01 | 811.3 | 4 |
| Algotom Vo, ±0.46 n search | all | 120 | 377.19 | 1616.0 | 16 |
| TomoPy Vo, default search | inside the default window, object in the field | 10 | 0.07 | 0.3 | 10 |
| TomoPy Vo, default search | Axis-offset magnitude ≤ 0.1 n, object in the field | 16 | 0.16 | 98.1 | 11 |
| TomoPy Vo, default search | all | 120 | 230.11 | 946.2 | 17 |
| TomoPy Vo, ±0.46 n search | inside the default window, object in the field | 10 | 252.22 | 378.0 | 3 |
| TomoPy Vo, ±0.46 n search | Axis-offset magnitude ≤ 0.1 n, object in the field | 16 | 252.22 | 823.3 | 6 |
| TomoPy Vo, ±0.46 n search | all | 120 | 354.39 | 1609.9 | 25 |

#### Algotom Vo on clean renders with the axis within 0.1 n, by search half-width (estimated offset, px)

| Scan | Columns | True offset (px) | default | ±0.1 n | ±0.2 n | ±0.3 n | ±0.46 n |
|---|---:|---:|---:|---:|---:|---:|---:|
| analytic-08 | 512 | -38.01 | -37.00 | -37.75 | -37.75 | -37.75 | +240.00 |
| analytic-14 | 512 | +16.67 | +16.50 | +16.50 | +16.50 | +16.50 | +240.00 |
| astra-11 | 512 | +50.98 | +35.00 | +51.00 | +51.00 | +51.00 | +240.00 |
| astra-22 | 512 | +45.35 | +2.50 | +45.50 | +45.50 | +45.50 | -203.00 |
| gvxr-06 | 1024 | +69.91 | +67.00 | +70.00 | +70.00 | +70.00 | +475.00 |
| gvxr-07 | 512 | -15.83 | -15.75 | -15.75 | -15.75 | -15.75 | +240.00 |
| tigre-07 | 1024 | -45.25 | -45.25 | -45.25 | -45.25 | -45.25 | -45.25 |
| tigre-10 | 512 | -3.50 | -3.50 | -3.50 | -3.50 | -3.50 | -3.50 |
| tomojax-01 | 1024 | +79.89 | +67.00 | +79.75 | +79.75 | +79.75 | +450.50 |
| tomojax-03 | 1024 | -43.00 | -43.00 | -43.00 | -43.00 | -43.00 | -420.75 |

#### TomoPy Vo on clean renders with the axis within 0.1 n, by search half-width (estimated offset, px)

| Scan | Columns | True offset (px) | default | ±0.1 n | ±0.2 n | ±0.3 n | ±0.46 n |
|---|---:|---:|---:|---:|---:|---:|---:|
| analytic-08 | 512 | -38.01 | -37.75 | -37.75 | -37.75 | -37.75 | +240.50 |
| analytic-14 | 512 | +16.67 | +16.50 | +16.50 | +16.50 | +16.50 | +240.50 |
| astra-11 | 512 | +50.98 | +51.00 | +51.00 | +51.00 | +51.00 | +51.00 |
| astra-22 | 512 | +45.35 | +45.50 | +45.50 | +45.50 | +45.50 | -202.75 |
| gvxr-06 | 1024 | +69.91 | +33.25 | +70.00 | +70.00 | +70.00 | +70.00 |
| gvxr-07 | 512 | -15.83 | -15.75 | -15.75 | -15.75 | -15.75 | +240.50 |
| tigre-07 | 1024 | -45.25 | -45.25 | -45.25 | -45.25 | -45.25 | -45.25 |
| tigre-10 | 512 | -3.50 | -3.50 | -3.50 | -3.50 | -3.50 | -3.50 |
| tomojax-01 | 1024 | +79.89 | +53.00 | +80.00 | +80.00 | +80.00 | +450.00 |
| tomojax-03 | 1024 | -43.00 | -43.00 | -43.00 | -43.00 | -43.00 | -421.00 |

Algotom Vo, default-width window centred on the true axis, clean, object in the field: 99 scans, median 0.11 px, worst 132.2, 86 within 1 px; of these, 38 with |offset| > 0.3 n: median 0.14, 25 within 1 px.

Algotom Vo, default-width window centred on the true axis, clean, object wider than the field: 21 scans, median 0.28 px, worst 25.8, 19 within 1 px; of these, 8 with |offset| > 0.3 n: median 0.44, 7 within 1 px.

TomoPy Vo, default-width window centred on the true axis, clean, object in the field: 99 scans, median 0.11 px, worst 50.2, 88 within 1 px; of these, 38 with |offset| > 0.3 n: median 0.15, 27 within 1 px.

TomoPy Vo, default-width window centred on the true axis, clean, object wider than the field: 21 scans, median 0.25 px, worst 25.8, 18 within 1 px; of these, 8 with |offset| > 0.3 n: median 0.44, 7 within 1 px.

#### Synthetic scans with the planted axis inside ±0.30 detector widths

This search width was selected after the earlier comparison. Times include the complete search on each scan.

| Method | Scans | Median abs. error (px) | 90th pct. | Worst | Within 1 px | Within 5 px | Failed | Median time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TomoJAX, default (direct fit) | 74 | 0.03 | 0.2 | 2.0 | 73 | 74 | 0 | 0.29 |
| Algotom Vo, ±0.30 n search | 74 | 107.44 | 714.1 | 1173.0 | 34 | 36 | 0 | 4.25 |
| TomoPy Vo, ±0.30 n search | 74 | 210.07 | 714.1 | 1173.0 | 33 | 35 | 0 | 19.74 |
| Algotom Vo, ±0.30 n search, ten cores | 74 | 107.44 | 714.1 | 1173.0 | 34 | 36 | 0 | 2.07 |
| TomoPy Vo, ±0.30 n search, ten cores | 74 | 210.07 | 714.1 | 1173.0 | 33 | 35 | 0 | 5.21 |

#### Real scans: axis shift under seeded crops (truth: (left − right) / 2 crop widths)

| Method | Crops | Median abs. error (px) | 90th pct. | Worst | Within 1 px | Within 5 px | Failed | Median time (s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TomoJAX, default (direct fit) | 96 | 0.03 | 0.2 | 1.1 | 95 | 96 | 0 | 0.57 |
| TomoJAX, `method="joint"` | 96 | 0.48 | 3.3 | 10.3 | 63 | 92 | 0 | 15.86 |
| Algotom Vo, default search | 96 | 61.88 | 340.1 | 493.2 | 32 | 34 | 0 | 38.88 |
| Algotom Vo, ±0.46 n search | 96 | 508.62 | 1196.9 | 2375.5 | 28 | 28 | 0 | 51.45 |
| TomoPy Vo, default search | 96 | 132.62 | 334.6 | 433.0 | 6 | 6 | 0 | 131.98 |
| TomoPy Vo, ±0.46 n search | 96 | 903.00 | 1884.8 | 2396.0 | 6 | 6 | 0 | 462.32 |
| Algotom Vo, ±0.30 n search | 96 | 0.25 | 39.2 | 993.0 | 81 | 82 | 0 | 48.67 |
| TomoPy Vo, ±0.30 n search | 96 | 102.25 | 363.1 | 993.0 | 33 | 33 | 0 | 340.39 |
| Algotom Vo, default search, ten cores | 96 | 61.88 | 340.1 | 493.2 | 32 | 34 | 0 | 19.25 |
| Algotom Vo, ±0.46 n search, ten cores | 96 | 508.62 | 1196.9 | 2375.5 | 28 | 28 | 0 | 26.44 |
| TomoPy Vo, default search, ten cores | 96 | 132.62 | 334.6 | 433.0 | 6 | 6 | 0 | 35.97 |
| TomoPy Vo, ±0.46 n search, ten cores | 96 | 903.00 | 1884.8 | 2396.0 | 6 | 6 | 0 | 113.44 |
| Algotom Vo, ±0.30 n search, ten cores | 96 | 0.25 | 39.2 | 993.0 | 81 | 82 | 0 | 23.76 |
| TomoPy Vo, ±0.30 n search, ten cores | 96 | 102.25 | 363.1 | 993.0 | 33 | 33 | 0 | 84.77 |

I13 159815 uncropped band against the beamline's Savu record (+120.0 px): TomoJAX, default (direct fit) +119.40; TomoJAX, `method="joint"` +128.67; Algotom Vo, default search +128.00; Algotom Vo, ±0.46 n search -1186.00; TomoPy Vo, default search +55.50; TomoPy Vo, ±0.46 n search -1180.50; Algotom Vo, ±0.30 n search +128.00; TomoPy Vo, ±0.30 n search +128.00; Algotom Vo, default search, ten cores +128.00; Algotom Vo, ±0.46 n search, ten cores -1186.00; TomoPy Vo, default search, ten cores +55.50; TomoPy Vo, ±0.46 n search, ten cores -1180.50; Algotom Vo, ±0.30 n search, ten cores +128.00; TomoPy Vo, ±0.30 n search, ten cores +128.00.
