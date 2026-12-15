
### 512³ circular cone


**FDK, 512³ circular cone**

| Library | Warm (s) | First call in a fresh process (s) | Peak GPU (GiB) | Error |
|---|---:|---:|---:|---:|
| TomoJAX | 0.635 | 3.49 | 1.55 | 0.1426 |
| ASTRA | 2.76 | 2.89 | 1.93 | 0.1426 |
| TIGRE | 0.763 | 0.868 | 0.885 | 0.1426 |
| LEAP | 1.6 | 1.68 | 1.92 | 0.1231 |
| CIL | 0.815 | 1.31 | 0.877 | 0.1651 |

**CGLS, 512³ circular cone**

| Library | 20 iterations (s), median [runs] | Peak GPU (GiB) | Error at 20 | Lowest error on the curve (iterations) |
|---|---:|---:|---:|---:|
| TomoJAX | 18.2 [3] | 8.39 | 0.07442 | 0.07442 (20) |
| ASTRA | 23.2 [3] | 4.02 | 0.0712 | 0.0712 (20) |
| TIGRE | 59.7 [3] | 0.885 | 0.07083 | 0.07083 (20) |
| LEAP | 105 [3] | 1.36 | 0.07477 | 0.07477 (20) |
| CIL | 70.8 [3] | 0.877 | 0.07356 | 0.07356 (20) |

**SIRT (nonnegative), 512³ circular cone**

| Library and relaxation | 50 iterations (s), median [runs] | Peak GPU (GiB) | Error at 50 | Lowest error on the curve (iterations) |
|---|---:|---:|---:|---:|
| TomoJAX (1.75, its default) | 44.3 [3] | 5.38 | 0.07063 | 0.05594 (100) |
| ASTRA, Relaxation 1.75 | 52.7 [3] | 4.02 | 0.07077 | 0.05542 (100) |
| ASTRA, default (1) | 52.6 [3] | 4.02 | 0.09622 | 0.05528 (200) |
| TIGRE, lmbda 1.75 | 63.7 [3] | 0.885 | 0.1214 | 0.06093 (200) |
| TIGRE, default (1) | 63.5 [3] | 0.885 | 0.1666 | 0.07749 (200) |
| LEAP (fixed 0.9) | 152 [3] | 1.36 | 0.08739 | 0.05373 (200) |
| CIL, relaxation 1.75 | 182 [3] | 0.877 | 0.07038 | 0.05518 (100) |
| CIL, default (1) | 177 [3] | 0.877 | 0.09578 | 0.0551 (200) |

TomoJAX with default settings (512³ circular cone), warm where available: CGLS 0.0726 after 38 iterations (held_out_prediction) in 21.2 s; SIRT 0.05434 after 31 iterations (projection_discrepancy) in 28.7 s

**CGLS at equal error, 512³ circular cone: time to reach 0.07477 (the highest of the libraries' lowest errors)**

| Library | Iterations to reach it | Time (s) | Against TomoJAX |
|---|---:|---:|---:|
| TomoJAX | 20 | 17.7 | 1.00× |
| ASTRA | 19 | 21.9 | 1.24× |
| TIGRE | 18 | 55.0 | 3.11× |
| CIL | 19 | 68.9 | 3.90× |
| LEAP | 20 | 103 | 5.85× |

At the tightest shared error (0.07442), the measured curves give:

| Configuration | Estimated seconds |
|---|---:|
| TomoJAX | 17.8 |
| ASTRA | 22.0 |
| TIGRE | 55.4 |
| LEAP | target not reached |
| CIL | 69.4 |

**SIRT at equal error, 512³ circular cone: time to reach 0.06093 (the highest of the libraries' lowest errors)**

| Library | Iterations to reach it | Time (s) | Against TomoJAX |
|---|---:|---:|---:|
| TomoJAX (1.75, its default) | 82 | 71.1 | 1.00× |
| ASTRA, Relaxation 1.75 | 81 | 82.6 | 1.16× |
| ASTRA, default (1) | 147 | 148 | 2.08× |
| TIGRE, lmbda 1.75 | 200 | 248 | 3.48× |
| CIL, relaxation 1.75 | 80 | 283 | 3.99× |
| LEAP (fixed 0.9) | 99 | 303 | 4.26× |
| CIL, default (1) | 144 | 494 | 6.94× |
| TIGRE, default (1) | — | target not reached | — |

At the tightest shared error (0.05594), the measured curves give:

| Configuration | Estimated seconds |
|---|---:|
| TomoJAX (1.75, its default) | 86.8 |
| ASTRA, Relaxation 1.75 | 99.8 |
| ASTRA, default (1) | 194 |
| TIGRE, lmbda 1.75 | target not reached |
| TIGRE, default (1) | target not reached |
| LEAP (fixed 0.9) | 504 |
| CIL, relaxation 1.75 | 343 |
| CIL, default (1) | 654 |

**FISTA at equal error, 512³ circular cone: time to reach 0.06394 (the highest of the libraries' lowest errors)**

| Library | Iterations to reach it | Time (s) | Against TomoJAX |
|---|---:|---:|---:|
| TomoJAX | 24 | 40.2 | 1.00× |
| TIGRE | 25 | 399 | 9.95× |
| CIL | 24 | 1059 | 26.38× |

At the tightest shared error (0.02412), the measured curves give:

| Configuration | Estimated seconds |
|---|---:|
| TomoJAX | 72.6 |
| TIGRE | target not reached |
| CIL | 2203 |

### 1024³ circular cone


**FDK, 1024³ circular cone**

| Library | Warm (s) | First call in a fresh process (s) | Peak GPU (GiB) | Error |
|---|---:|---:|---:|---:|
| TomoJAX | 5.62 | 8.34 | 9.23 | 0.1902 |
| ASTRA | 24.6 | 24.7 | 13.2 | 0.1902 |
| TIGRE | 7.5 | 7.72 | 4.59 | 0.1902 |
| LEAP | 18.0 | 18.0 | 13.1 | 0.1603 |
| CIL | 9.35 | 10.1 | 4.59 | 0.2076 |

**CGLS, 1024³ circular cone**

| Library | 20 iterations (s), median [runs] | Peak GPU (GiB) | Error at 20 | Lowest error on the curve (iterations) |
|---|---:|---:|---:|---:|
| TomoJAX | 290 [3] | 24.5 | 0.06863 | 0.06863 (20) |
| ASTRA | 369 [3] | 29.9 | 0.06833 | 0.06833 (20) |
| TIGRE | 663 [3] | 4.59 | 0.06762 | 0.06762 (20) |
| LEAP | 1094 [1] | 8.71 | 0.06673 | 0.06673 (20) |
| CIL | 1008 [1] | 4.59 | 0.06806 | 0.06806 (20) |

**SIRT (nonnegative), 1024³ circular cone**

| Library and relaxation | 50 iterations (s), median [runs] | Peak GPU (GiB) | Error at 50 | Lowest error on the curve (iterations) |
|---|---:|---:|---:|---:|
| TomoJAX (1.75, its default) | 713 [1] | 24.5 | 0.07488 | 0.07488 (50) |
| ASTRA, Relaxation 1.75 | 859 [1] | 29.9 | 0.07508 | 0.07508 (50) |
| ASTRA, default (1) | 859 [1] | 29.9 | 0.1009 | 0.1009 (50) |
| TIGRE, lmbda 1.75 | 784 [1] | 4.59 | 0.1257 | 0.1257 (50) |
| TIGRE, default (1) | 775 [1] | 4.59 | 0.1702 | 0.1702 (50) |
| LEAP (fixed 0.9) | 1960 [1] | 8.71 | 0.09235 | 0.09235 (50) |
| CIL, relaxation 1.75 | 2556 [1] | 4.59 | 0.07476 | 0.07476 (50) |
| CIL, default (1) | 2506 [1] | 4.59 | 0.1005 | 0.1005 (50) |

TomoJAX with default settings (1024³ circular cone), warm where available: CGLS 0.06887 after 40 iterations (held_out_prediction) in 364.8 s; SIRT 0.05185 after 39 iterations (projection_discrepancy) in 1316.7 s

**CGLS at equal error, 1024³ circular cone: time to reach 0.06863 (the highest of the libraries' lowest errors)**

| Library | Iterations to reach it | Time (s) | Against TomoJAX |
|---|---:|---:|---:|
| TomoJAX | 20 | 290 | 1.00× |
| ASTRA | 20 | 365 | 1.26× |
| TIGRE | 19 | 648 | 2.23× |
| CIL | 20 | 992 | 3.42× |
| LEAP | 18 | 1013 | 3.49× |

**SIRT at equal error, 1024³ circular cone: time to reach 0.1257 (the highest of the libraries' lowest errors)**

| Library | Iterations to reach it | Time (s) | Against TomoJAX |
|---|---:|---:|---:|
| TomoJAX (1.75, its default) | 19 | 289 | 1.00× |
| ASTRA, Relaxation 1.75 | 20 | 359 | 1.24× |
| ASTRA, default (1) | 34 | 591 | 2.04× |
| TIGRE, lmbda 1.75 | 50 | 776 | 2.68× |
| CIL, relaxation 1.75 | 19 | 1078 | 3.73× |
| LEAP (fixed 0.9) | 29 | 1119 | 3.87× |
| CIL, default (1) | 33 | 1697 | 5.86× |
| TIGRE, default (1) | — | target not reached | — |

At the tightest shared error (0.07488), the measured curves give:

| Configuration | Estimated seconds |
|---|---:|
| TomoJAX (1.75, its default) | 714 |
| ASTRA, Relaxation 1.75 | target not reached |
| ASTRA, default (1) | target not reached |
| TIGRE, lmbda 1.75 | target not reached |
| TIGRE, default (1) | target not reached |
| LEAP (fixed 0.9) | target not reached |
| CIL, relaxation 1.75 | 2558 |
| CIL, default (1) | target not reached |

### FIPS Walnut 1, three orbits


**FDK, FIPS Walnut 1, three orbits**

| Library | Warm (s) | First call in a fresh process (s) | Peak GPU (GiB) | Error |
|---|---:|---:|---:|---:|
| TomoJAX | 1.46 | 4.49 | 1.48 | 0.08666 |
| ASTRA | 4 | 4.12 | 3.32 | 0.1021 |
| LEAP | 3.01 | 3.12 | 3.3 | 0.08641 |

**CGLS, FIPS Walnut 1, three orbits**

| Library | 20 iterations (s), median [runs] | Peak GPU (GiB) | Error at 20 | Lowest error on the curve (iterations) |
|---|---:|---:|---:|---:|
| TomoJAX | 61.3 [3] | 10.4 | 0.05 | 0.05 (20) |
| ASTRA | 57.7 [3] | 6.78 | 0.09795 | 0.03262 (40) |
| TIGRE | 118 [3] | 0.822 | 0.06114 | 0.04164 (40) |
| LEAP | 163 [3] | 2.05 | 0.04138 | 0.04138 (20) |
| CIL | 79.3 [3] | 3.32 | 0.09431 | 0.03289 (40) |

**SIRT (nonnegative), FIPS Walnut 1, three orbits**

| Library and relaxation | 50 iterations (s), median [runs] | Peak GPU (GiB) | Error at 50 | Lowest error on the curve (iterations) |
|---|---:|---:|---:|---:|
| TomoJAX (1.75, its default) | 149 [3] | 6.44 | 0.1546 | 0.05215 (200) |
| ASTRA, Relaxation 1.75 | 136 [3] | 6.78 | 0.1555 | 0.05406 (200) |
| ASTRA, default (1) | 136 [3] | 6.78 | 0.2222 | 0.08802 (200) |
| TIGRE, lmbda 1.75 | 128 [3] | 0.822 | 0.2908 | 0.1238 (200) |
| TIGRE, default (1) | 127 [3] | 0.822 | 0.3814 | 0.1781 (200) |
| LEAP (fixed 0.9) | 266 [3] | 2.05 | 0.1654 | 0.06187 (200) |
| CIL, relaxation 1.75 | 206 [3] | 3.32 | 0.1555 | 0.05406 (200) |
| CIL, default (1) | 199 [3] | 3.32 | 0.2222 | 0.08802 (200) |

TomoJAX with default settings (FIPS Walnut 1, three orbits), warm where available: CGLS 0.04024 after 64 iterations (held_out_prediction) in 114.0 s; SIRT 0.03733 after 50 iterations (iteration_limit) in 148.9 s

**CGLS at equal error, FIPS Walnut 1, three orbits: time to reach 0.05 (the highest of the libraries' lowest errors)**

| Library | Iterations to reach it | Time (s) | Against TomoJAX |
|---|---:|---:|---:|
| TomoJAX | 20 | 58.2 | 1.00× |
| ASTRA | 32 | 87.4 | 1.50× |
| CIL | 32 | 121 | 2.09× |
| LEAP | 18 | 146 | 2.50× |
| TIGRE | 30 | 171 | 2.94× |

**SIRT at equal error, FIPS Walnut 1, three orbits: time to reach 0.1238 (the highest of the libraries' lowest errors)**

| Library | Iterations to reach it | Time (s) | Against TomoJAX |
|---|---:|---:|---:|
| ASTRA, Relaxation 1.75 | 74 | 195 | 0.94× |
| TomoJAX (1.75, its default) | 73 | 207 | 1.00× |
| CIL, relaxation 1.75 | 74 | 295 | 1.43× |
| ASTRA, default (1) | 130 | 337 | 1.63× |
| LEAP (fixed 0.9) | 84 | 424 | 2.05× |
| TIGRE, lmbda 1.75 | 200 | 483 | 2.34× |
| CIL, default (1) | 130 | 494 | 2.39× |
| TIGRE, default (1) | — | target not reached | — |

At the tightest shared error (0.05406), the measured curves give:

| Configuration | Estimated seconds |
|---|---:|
| TomoJAX (1.75, its default) | 537 |
| ASTRA, Relaxation 1.75 | target not reached |
| ASTRA, default (1) | target not reached |
| TIGRE, lmbda 1.75 | target not reached |
| TIGRE, default (1) | target not reached |
| LEAP (fixed 0.9) | target not reached |
| CIL, relaxation 1.75 | 769 |
| CIL, default (1) | target not reached |

### 512 × 512 × 128 laminography


**FBP, 512 × 512 × 128 laminography**

| Library | Warm (s) | First call in a fresh process (s) | Peak GPU (GiB) | Error |
|---|---:|---:|---:|---:|
| TomoJAX | 0.368 | 2.95 | 0.574 | 0.7114 |

**CGLS, 512 × 512 × 128 laminography**

| Library | 20 iterations (s), median [runs] | Peak GPU (GiB) | Error at 20 | Lowest error on the curve (iterations) |
|---|---:|---:|---:|---:|
| TomoJAX | 11.3 [3] | 3.97 | 0.3203 | 0.3203 (20) |
| ASTRA | 15.5 [3] | 3.76 | 0.3187 | 0.3157 (40) |

**SIRT (nonnegative), 512 × 512 × 128 laminography**

| Library and relaxation | 50 iterations (s), median [runs] | Peak GPU (GiB) | Error at 50 | Lowest error on the curve (iterations) |
|---|---:|---:|---:|---:|
| TomoJAX (1.75, its default) | 23.3 [3] | 3.31 | 0.3353 | 0.2542 (400) |
| ASTRA, Relaxation 1.75 | 36.0 [3] | 3.76 | 0.3351 | 0.2512 (400) |
| ASTRA, default (1) | 36.1 [3] | 3.76 | 0.3898 | 0.2533 (400) |

TomoJAX with default settings (512 × 512 × 128 laminography), warm where available: CGLS 0.3176 after 50 iterations (held_out_prediction) in 16.1 s; SIRT 0.2526 after 42 iterations (projection_discrepancy) in 20.2 s

**CGLS at equal error, 512 × 512 × 128 laminography: time to reach 0.3203 (the highest of the libraries' lowest errors)**

| Library | Iterations to reach it | Time (s) | Against TomoJAX |
|---|---:|---:|---:|
| TomoJAX | 20 | 11.5 | 1.00× |
| ASTRA | 20 | 15.3 | 1.33× |

**SIRT at equal error, 512 × 512 × 128 laminography: time to reach 0.2542 (the highest of the libraries' lowest errors)**

| Library | Iterations to reach it | Time (s) | Against TomoJAX |
|---|---:|---:|---:|
| ASTRA, Relaxation 1.75 | 248 | 172 | 0.95× |
| TomoJAX (1.75, its default) | 400 | 180 | 1.00× |
| ASTRA, default (1) | 391 | 270 | 1.50× |

### 1024 × 1024 × 256 laminography


**FBP, 1024 × 1024 × 256 laminography**

| Library | Warm (s) | First call in a fresh process (s) | Peak GPU (GiB) | Error |
|---|---:|---:|---:|---:|
| TomoJAX | 4.65 | 7.08 | 2.36 | 0.7126 |

**CGLS, 1024 × 1024 × 256 laminography**

| Library | 20 iterations (s), median [runs] | Peak GPU (GiB) | Error at 20 | Lowest error on the curve (iterations) |
|---|---:|---:|---:|---:|
| TomoJAX | 171 [3] | 28.8 | 0.3206 | 0.3206 (20) |
| ASTRA | 238 [3] | 27.9 | 0.3197 | 0.3197 (20) |

**SIRT (nonnegative), 1024 × 1024 × 256 laminography**

| Library and relaxation | 50 iterations (s), median [runs] | Peak GPU (GiB) | Error at 50 | Lowest error on the curve (iterations) |
|---|---:|---:|---:|---:|
| TomoJAX (1.75, its default) | 364 [1] | 24.2 | 0.3373 | 0.3373 (50) |
| ASTRA, Relaxation 1.75 | 566 [1] | 27.9 | 0.3371 | 0.3371 (50) |
| ASTRA, default (1) | 566 [1] | 27.9 | 0.3908 | 0.3908 (50) |

**CGLS at equal error, 1024 × 1024 × 256 laminography: time to reach 0.3206 (the highest of the libraries' lowest errors)**

| Library | Iterations to reach it | Time (s) | Against TomoJAX |
|---|---:|---:|---:|
| TomoJAX | 20 | 167 | 1.00× |
| ASTRA | 20 | 234 | 1.40× |

**SIRT at equal error, 1024 × 1024 × 256 laminography: time to reach 0.3373 (the highest of the libraries' lowest errors)**

| Library | Iterations to reach it | Time (s) | Against TomoJAX |
|---|---:|---:|---:|
| TomoJAX (1.75, its default) | 50 | 353 | 1.00× |
| ASTRA, Relaxation 1.75 | 50 | 566 | 1.61× |
| ASTRA, default (1) | — | target not reached | — |

**Forward projection of the truth against the exact data (relative L2)**

| Library | cone512 | cone1024 | walnut | lamino512 | lamino1024 |
|---|---:|---:|---:|---:|---:|
| TomoJAX | 0.0016 | 0.0008 | 0.0241 | 0.0020 | 0.0010 |
| ASTRA | 0.0016 | 0.0008 | 0.0241 | 0.0020 | 0.0010 |
| TIGRE | 0.0019 | 0.0009 | 0.0245 | — | — |
| LEAP | 0.0026 | 0.0022 | 0.0330 | — | — |
| CIL | 0.0017 | 0.0009 | 0.0241 | — | — |

**Adjoint mismatch |⟨Ax, y⟩ − ⟨x, Aᵀy⟩| relative (one positive draw; range over three Gaussian draws)**

| Library | cone512 positive | cone512 signed (range) | cone1024 positive | cone1024 signed (range) | walnut positive | walnut signed (range) | lamino512 positive | lamino512 signed (range) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| TomoJAX | 1.8e-11 | 6.3e-08 – 2.3e-06 | 1.4e-11 | 3.8e-08 – 8.2e-07 | 4.3e-11 | 1.0e-07 – 8.4e-07 | 1.8e-10 | 5.7e-07 – 1.6e-05 |
| ASTRA | 1.9e-02 | 7.7e-02 – 3.5e-01 | 1.9e-02 | 1.8e-02 – 1.9e-01 | 4.5e-02 | 2.5e-01 – 1.1e+00 | 1.1e-06 | 1.8e-01 – 1.2e+00 |
| TIGRE | 7.8e-07 | 3.1e-02 – 1.4e+00 | 4.1e-07 | 5.6e-02 – 3.8e-01 | 5.5e-07 | 4.2e-01 – 9.1e-01 | — | — |
| LEAP | 1.3e-03 | 7.2e-02 – 6.7e-01 | 6.1e-04 | 1.0e-02 – 2.1e-01 | 3.1e-04 | 5.4e-02 – 2.5e-01 | — | — |
| CIL | 1.8e-07 | 1.6e-01 – 6.7e-01 | 1.6e-06 | 1.7e-03 – 1.3e-01 | 4.5e-02 | 2.5e-01 – 1.1e+00 | — | — |

**TomoJAX FISTA-TV error against the TV weight, 100 iterations (weight as a multiple of the automatic one)**

| Case | Automatic weight | 0.1× | 0.2× | 0.5× | 1× | 2× | 5× | 10× | Best factor | Default run (error, iterations, s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| par512 | 3.89e-06 | 0.1503 | 0.1128 | 0.04585 | 0.02698 | 0.0235 | 0.02521 | 0.03043 | 2× | 0.02617 (200, 38 s) |
| lamino512 | 1.74e-06 | 0.2582 | 0.2504 | 0.2431 | 0.24 | 0.2358 | 0.2267 | 0.2165 | 10× | 0.2365 (200, 253 s) |
| cone512 | 1.55e-06 | 0.1393 | 0.1061 | 0.04275 | 0.01928 | 0.01637 | 0.01978 | 0.02563 | 2× | 0.0189 (200, 222 s) |
| walnut-sparse20 | 2.17e-06 | 0.09684 | 0.08887 | 0.07394 | 0.06449 | 0.0635 | 0.07851 | 0.09737 | 2× | 0.06503 (200, 103 s) |

**FISTA-TV across libraries on the 512³ cone scan, each at its lowest measured reconstruction error in the weight sweep**

| Library | Iterations | Weight | Error | Time (s) | Peak GPU (GiB) |
|---|---:|---:|---:|---:|---:|
| TomoJAX (best of sweep) | 100 | 3.1e-06 | 0.01637 | 117 | 5.68 |
| TomoJAX (default stopping and weight, first call) | 200 | 1.6e-06 | 0.0189 | 224 | 5.68 |
| TIGRE | 100 | 0.01 | 0.1784 | 766 | 2.82 |
| CIL | 50 | 1 | 0.02412 | 2087 | 0.88 |

**Cone 512³ FISTA-TV at matched iteration counts and the selected weights**

| Iterations | Library | Weight | Time (s) | Error | Peak GPU (GiB) |
|---:|---|---:|---:|---:|---:|
| 1 | TomoJAX | 3.1e-06 | 15.6 | 0.5250 | 5.68 |
| 1 | TIGRE | 0.01 | 285 | 0.5322 | 2.82 |
| 1 | CIL | 1 | 44.7 | 0.5181 | 0.88 |
| 5 | TomoJAX | 3.1e-06 | 20.4 | 0.2907 | 5.68 |
| 5 | TIGRE | 0.01 | 303 | 0.2702 | 2.82 |
| 5 | CIL | 1 | 224 | 0.2871 | 0.88 |
| 10 | TomoJAX | 3.1e-06 | 25.4 | 0.1573 | 5.68 |
| 10 | TIGRE | 0.01 | 327 | 0.1486 | 2.82 |
| 10 | CIL | 1 | 443 | 0.1552 | 0.88 |
| 25 | TomoJAX | 3.1e-06 | 40.9 | 0.0612 | 5.68 |
| 25 | TIGRE | 0.01 | 399 | 0.0639 | 2.82 |
| 25 | CIL | 1 | 1102 | 0.0602 | 0.88 |
| 50 | TomoJAX | 3.1e-06 | 66.6 | 0.0254 | 5.68 |
| 50 | TIGRE | 0.01 | 526 | 0.0745 | 2.82 |
| 50 | CIL | 1 | 2203 | 0.0241 | 0.88 |
| 100 | TomoJAX | 3.1e-06 | 117 | 0.0164 | 5.68 |
| 100 | TIGRE | 0.01 | 804 | 0.1784 | 2.82 |
