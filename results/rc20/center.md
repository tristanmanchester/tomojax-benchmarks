
#### Stress suite (combined defects)

| Method | Median abs. error (px) | 90th pct. | Worst | Within 1 px | Within 5 px | Median time (s) |
|---|---:|---:|---:|---:|---:|---:|
| TomoJAX `tj.align(fit="center")` | 0.32 | 1.1 | 2.4 | 71 | 80 | 0.09 |
| Algotom 1.7 `find_center_vo`, default search | 74.59 | 133.5 | 161.1 | 3 | 3 | 0.20 |
| Algotom 1.7 `find_center_vo`, wide search | 170.15 | 263.3 | 300.8 | 2 | 5 | 0.47 |
| TomoPy 1.15 `find_center_vo`, default search | 53.41 | 143.9 | 180.6 | 3 | 8 | 0.85 |
| TomoPy 1.15 `find_center_vo`, wide search | 163.34 | 263.3 | 300.8 | 2 | 5 | 1.29 |

Algotom 1.7 `find_center_vo`: 16 of 80 truths lie inside its default ±32 px search; there the median error is 17.1 px and 2 are within 1 px. TomoJAX on the same scans: median 0.38 px, worst 0.92 px.
TomoPy 1.15 `find_center_vo`: 26 of 80 truths lie inside its default ±50 px search; there the median error is 18.0 px and 3 are within 1 px. TomoJAX on the same scans: median 0.33 px, worst 0.92 px.

#### Stress suite (clean)

| Method | Median abs. error (px) | 90th pct. | Worst | Within 1 px | Within 5 px | Median time (s) |
|---|---:|---:|---:|---:|---:|---:|
| TomoJAX `tj.align(fit="center")` | 0.01 | 0.0 | 0.1 | 80 | 80 | 0.08 |
| Algotom 1.7 `find_center_vo`, default search | 85.43 | 128.1 | 128.2 | 18 | 20 | 0.20 |
| Algotom 1.7 `find_center_vo`, wide search | 207.02 | 244.2 | 301.1 | 14 | 14 | 0.46 |
| TomoPy 1.15 `find_center_vo`, default search | 9.78 | 127.9 | 128.2 | 34 | 37 | 0.85 |
| TomoPy 1.15 `find_center_vo`, wide search | 206.89 | 244.1 | 302.6 | 15 | 15 | 1.29 |

Algotom 1.7 `find_center_vo`: 16 of 80 truths lie inside its default ±32 px search; there the median error is 0.0 px and 16 are within 1 px. TomoJAX on the same scans: median 0.02 px, worst 0.03 px.
TomoPy 1.15 `find_center_vo`: 26 of 80 truths lie inside its default ±50 px search; there the median error is 0.0 px and 26 are within 1 px. TomoJAX on the same scans: median 0.01 px, worst 0.03 px.

#### 22 DIAD bands

| Method | vs opposite-views, median (px) | worst (px) | ±120 px crop consistency, median (px) | worst (px) | Median time (s) |
|---|---:|---:|---:|---:|---:|
| TomoJAX | 0.02 | 0.33 | 0.01 | 0.14 | 0.96 |
| Algotom Vo, default | 0.26 | 1.71 | 0.25 | 126.00 | 19.59 |
| Algotom Vo, wide | 0.26 | 1.71 | 0.25 | 126.00 | 23.17 |
| TomoPy Vo, default | 0.30 | 1.21 | 98.62 | 145.00 | 41.83 |
| TomoPy Vo, wide | 0.30 | 1.21 | 0.25 | 1.25 | 92.75 |

22 bands scored.
