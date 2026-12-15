Median seconds from launch through fsync. The reused copy originally took 96.0 s to prepare for ASTRA, CIL, LEAP, Nabu, TIGRE, TomoPy and tomocupy. Nabu also used a 0.1 s NXtomo wrapper.

## full, harness

| Library and method | One-time preparation (s) | 1xv100s | 4xv100s | 1xblackwell | 8xblackwell | Relative L2 | Noise | Edge width (px) | 3 px disk contrast |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TomoJAX Fourier | 0 | 52.87 (52.48–54.68) | 46.33 (45.70–50.87) | 17.65 (17.09–32.63) | 20.28 (20.01–20.63) | 0.190 | 0.197 | 1.250 | 1.013 |
| TomoJAX Fourier (ramp) | 0 | 55.65 (54.29–58.28) | 48.60 (44.92–51.19) | 18.71 (18.22–18.83) | 19.44 (19.21–19.86) | 0.127 | 0.131 | 1.500 | 1.003 |
| TomoJAX FBP | 0 | 212.58 (210.89–212.78) | 64.42 (63.43–66.47) | 64.54 (64.30–64.89) | 25.10 (25.01–26.81) | 0.129 | 0.133 | 1.500 | 1.003 |
| tomocupy fourierrec | 96 | 108.88 (107.90–125.49) | 65.37 (58.57–71.78) | 72.68 (71.86–76.30) | 44.57 (43.81–47.05) | 0.189 | 0.196 | 1.250 | 1.013 |
| tomocupy linerec | 96 | 692.61 (692.13–693.37) | 188.88 (188.73–189.44) | 178.49 (177.90–178.99) | 46.80 (46.38–47.15) | 0.129 | 0.133 | 1.500 | 1.005 |
| TomoPy gridrec (40 CPU cores) | 96 | 378.74 (377.84–383.53) | — | 146.90 (142.92–148.40) | — | 0.219 | 0.223 | 1.250 | 1.096 |
| httomo LPRec | 0 | 799.21 (796.61–800.58) | 409.19 (408.29–410.46) | 205.00 (203.50–205.19) | — | 0.189 | 0.196 | 1.250 | 1.014 |
| httomo FBP | 0 | 1245.98 (1221.68–1314.58) | 522.39 (520.50–524.60) | 329.18 (327.16–329.40) | 136.63 (135.90–137.45) | 0.236 | 0.164 | 1.750 | 1.409 |
| ASTRA FBP | 96 | 715.36 (714.95–718.12) | 197.55 (195.96–198.37) | 175.38 (173.49–177.15) | 44.23 (42.51–44.57) | 0.129 | 0.133 | 1.500 | 1.003 |
| TIGRE FBP | 96 | 532.64 (529.93–562.62) | 161.19 (155.69–165.67, row split) | 176.21 (170.78–176.35) | 49.06 (47.84–50.40, row split) | 0.129 | 0.133 | 1.500 | 1.003 |
| LEAP FBP | 96 | 703.54 (702.53–709.72) | 193.94 (188.00–196.16, row split) | 217.70 (217.50–219.35) | 48.40 (48.20–48.69, row split) | 0.105 | 0.108 | 1.750 | 0.996 |
| CIL FBP | 96 | 1146.58 (1146.22–1151.43) | 308.47 (308.24–309.08) | 314.03 (313.98–323.73) | 78.61 (77.15–79.21) | 0.132 | 0.137 | 1.500 | 1.028 |
| Nabu FBP | 96.1 | 503.17 (502.77–580.15) | 178.90 (170.25–182.37) | 185.33 (182.30–190.32) | 70.64 (68.98–70.97) | 0.129 | 0.133 | 1.500 | 1.004 |
| Nabu HBP | 96.1 | 304.78 (301.80–344.85) | 119.74 (119.31–120.99) | 132.58 (131.42–133.39) | 63.99 (63.78–65.32) | 0.111 | 0.115 | 1.750 | 0.999 |

## band256, harness

| Library and method | One-time preparation (s) | 1xv100s | 4xv100s | 1xblackwell | 8xblackwell | Relative L2 | Noise | Edge width (px) | 3 px disk contrast |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TomoJAX Fourier | 0 | 20.70 (13.24–21.10) | 12.98 (11.96–13.11) | 6.23 (5.76–7.19) | 7.85 (7.83–7.86) | 0.190 | 0.197 | 1.250 | 1.013 |
| TomoJAX Fourier (ramp) | 0 | 12.49 (12.33–12.86) | 12.57 (11.96–12.76) | 5.96 (5.95–6.11) | 7.77 (7.75–7.91) | 0.127 | 0.131 | 1.500 | 1.003 |
| TomoJAX FBP | 0 | 34.40 (34.30–35.06) | 17.45 (16.70–19.11) | 12.48 (12.33–12.64) | 9.31 (9.03–10.19) | 0.129 | 0.133 | 1.500 | 1.003 |
| tomocupy fourierrec | 96 | 29.27 (23.78–29.51) | 18.00 (17.73–18.52) | 19.25 (17.77–23.14) | 19.51 (18.89–19.89) | 0.189 | 0.196 | 1.250 | 1.013 |
| tomocupy linerec | 96 | 94.83 (94.61–94.92) | 34.76 (33.71–35.33) | 30.12 (29.84–30.64) | 19.27 (18.46–19.49) | 0.129 | 0.133 | 1.500 | 1.005 |
| TomoPy gridrec (40 CPU cores) | 96 | 43.32 (42.87–46.63) | — | 20.76 (18.23–21.16) | — | 0.219 | 0.223 | 1.250 | 1.096 |
| httomo LPRec | 0 | 104.27 (103.82–104.73) | 66.11 (65.97–66.29) | 44.87 (43.85–45.85) | 42.65 (37.00–44.31) | 0.189 | 0.196 | 1.250 | 1.014 |
| httomo FBP | 0 | 154.74 (154.14–155.95) | 90.59 (90.39–91.50) | 59.46 (54.31–69.92) | 39.78 (39.23–44.58) | 0.236 | 0.164 | 1.750 | 1.409 |
| ASTRA FBP | 96 | 87.26 (85.82–88.79) | 26.11 (25.98–26.18) | 22.72 (22.71–23.79) | 10.02 (9.93–11.08) | 0.129 | 0.133 | 1.500 | 1.003 |
| TIGRE FBP | 96 | 67.70 (64.59–68.53) | 21.84 (21.82–22.26, row split) | 23.90 (23.36–25.81) | 9.21 (7.72–9.92, row split) | 0.129 | 0.133 | 1.500 | 1.003 |
| LEAP FBP | 96 | 86.51 (85.12–88.47) | 25.32 (25.13–25.39, row split) | 28.21 (27.98–28.83) | 9.00 (8.68–10.30, row split) | 0.105 | 0.108 | 1.750 | 0.996 |
| CIL FBP | 96 | 142.04 (141.29–142.37) | 40.78 (40.35–40.93) | 45.49 (41.42–50.40) | 18.57 (16.21–19.81) | 0.132 | 0.137 | 1.500 | 1.028 |
| Nabu FBP | 96.1 | 107.10 (99.71–110.81) | 58.74 (58.04–58.78) | 53.41 (52.04–57.39) | 44.08 (43.33–45.83) | 0.129 | 0.133 | 1.500 | 1.004 |
| Nabu HBP | 96.1 | 74.60 (74.50–74.86) | 52.67 (52.34–53.12) | 44.22 (44.02–44.98) | 44.12 (43.31–45.62) | 0.111 | 0.115 | 1.750 | 0.999 |

## full, tuning

| Library and method | One-time preparation (s) | 1xv100s | 4xv100s | 1xblackwell | 8xblackwell | Relative L2 | Noise | Edge width (px) | 3 px disk contrast |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TomoJAX Fourier | 0 | 50.94 (49.87–53.47) | 45.95 (45.25–50.86) | 17.96 (17.84–18.31) | 19.29 (19.29–19.34) | 0.190 | 0.197 | 1.250 | 1.013 |
| TomoJAX Fourier (ramp) | 0 | 54.15 (52.20–54.83) | 47.20 (44.61–49.35) | 18.09 (17.90–19.12) | 19.52 (19.41–19.65) | 0.127 | 0.131 | 1.500 | 1.003 |
| tomocupy fourierrec | 96 | 103.87 (103.57–105.82, chunk 16) | 50.71 (49.70–52.44, chunk 16) | 64.94 (64.61–65.22, chunk 16) | 39.34 (39.19–39.35, chunk 32) | 0.189 | 0.196 | 1.250 | 1.013 |
| tomocupy fourierrec (Parzen) | 96 | 101.57 (101.56–103.51, chunk 8) | 50.46 (50.22–50.72, chunk 16) | — | — | 0.044 | 0.022 | 5.750 | 0.606 |
| tomocupy linerec | 96 | 686.68 (686.41–686.79, chunk 8) | 184.33 (184.10–184.49, chunk 8) | 177.74 (177.48–177.81, chunk 8) | 40.56 (40.36–40.95, chunk 16) | 0.129 | 0.133 | 1.500 | 1.005 |
| httomo LPRec | 0 | — | — | — | 157.76 (155.91–160.11) | 0.189 | 0.196 | 1.250 | 1.014 |

## band256, tuning

| Library and method | One-time preparation (s) | 1xv100s | 4xv100s | 1xblackwell | 8xblackwell | Relative L2 | Noise | Edge width (px) | 3 px disk contrast |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TomoJAX Fourier | 0 | 13.38 (13.11–17.27) | 13.07 (12.67–13.33) | 6.34 (6.18–6.50) | 7.99 (7.97–8.06) | 0.190 | 0.197 | 1.250 | 1.013 |
| TomoJAX Fourier (ramp) | 0 | 11.97 (11.97–12.14) | 12.81 (11.91–13.42) | 5.91 (5.88–6.20) | 7.99 (7.96–8.36) | 0.127 | 0.131 | 1.500 | 1.003 |
| tomocupy fourierrec | 96 | 23.38 (22.94–23.53, chunk 8) | 17.62 (17.17–17.93, chunk 8) | 16.98 (16.61–17.21, chunk 8) | 18.88 (18.76–19.34, chunk 16) | 0.189 | 0.196 | 1.250 | 1.013 |
| tomocupy fourierrec (Parzen) | 96 | 23.57 (23.52–23.70, chunk 8) | 17.40 (17.39–18.19, chunk 8) | — | — | 0.044 | 0.022 | 5.750 | 0.606 |
| tomocupy linerec | 96 | 92.20 (91.80–92.60, chunk 8) | 33.84 (33.54–33.84, chunk 8) | 29.60 (29.58–29.86, chunk 8) | 17.95 (17.72–20.15, chunk 8) | 0.129 | 0.133 | 1.500 | 1.005 |

## full, filters

| Library and method | One-time preparation (s) | 1xv100s | 4xv100s | 1xblackwell | 8xblackwell | Relative L2 | Noise | Edge width (px) | 3 px disk contrast |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TomoJAX Fourier | 0 | 53.23 (49.56–56.12) | 47.06 (45.33–52.77) | 17.59 (17.47–18.88) | 19.28 (19.24–19.63) | 0.190 | 0.197 | 1.250 | 1.013 |
| TomoJAX Fourier (ramp) | 0 | 52.70 (51.70–56.03) | 47.51 (45.66–50.35) | 18.27 (18.12–18.42) | 19.50 (19.39–19.55) | 0.127 | 0.131 | 1.500 | 1.003 |
| TomoJAX Fourier (Shepp–Logan) | 0 | 55.91 (52.38–57.40) | 46.66 (46.48–48.33) | 18.12 (17.99–18.30) | 19.44 (19.00–19.47) | 0.106 | 0.109 | 2.000 | 0.995 |
| tomocupy fourierrec (Parzen) | 96 | 105.50 (104.29–106.26, chunk 16) | 50.85 (50.45–53.41, chunk 16) | 66.95 (66.87–67.10, chunk 8) | 38.94 (37.99–39.48, chunk 16) | 0.044 | 0.022 | 5.750 | 0.606 |

## band256, filters

| Library and method | One-time preparation (s) | 1xv100s | 4xv100s | 1xblackwell | 8xblackwell | Relative L2 | Noise | Edge width (px) | 3 px disk contrast |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TomoJAX Fourier | 0 | 12.98 (12.81–13.02) | 12.60 (12.16–12.89) | 6.24 (5.95–6.31) | 8.32 (8.06–8.50) | 0.190 | 0.197 | 1.250 | 1.013 |
| TomoJAX Fourier (ramp) | 0 | 12.63 (12.47–12.70) | 12.53 (12.49–13.52) | 6.03 (5.96–6.09) | 8.14 (8.06–8.46) | 0.127 | 0.131 | 1.500 | 1.003 |
| TomoJAX Fourier (Shepp–Logan) | 0 | 12.48 (11.93–12.73) | 12.33 (12.01–12.97) | 5.94 (5.81–5.98) | 7.89 (7.85–8.03) | 0.106 | 0.109 | 2.000 | 0.995 |
| tomocupy fourierrec (Parzen) | 96 | 24.15 (24.12–25.21, chunk 8) | 18.73 (17.63–19.32, chunk 8) | 17.75 (17.41–17.89, chunk 8) | 19.29 (19.26–19.34, chunk 8) | 0.044 | 0.022 | 5.750 | 0.606 |

## Fastest competing method and its paired TomoJAX time

| Region | Setup | Fastest other (s) | Fastest TomoJAX (s) | Ratio | TomoJAX at comparable or better phantom error and resolution (s) | Ratio |
|---|---|---|---|---:|---|---:|
| full | 1xv100s | tomocupy fourierrec (Parzen) 101.57 | TomoJAX Fourier 50.94 | 1.99× | — | — |
| full | 4xv100s | tomocupy fourierrec (Parzen) 50.46 | TomoJAX Fourier 45.95 | 1.10× | — | — |
| full | 1xblackwell | tomocupy fourierrec 64.94 | TomoJAX Fourier 17.96 | 3.62× | TomoJAX Fourier 17.96 | 3.62× |
| full | 8xblackwell | tomocupy fourierrec (Parzen) 38.94 | TomoJAX Fourier 19.28 | 2.02× | — | — |
| band256 | 1xv100s | tomocupy fourierrec 23.38 | TomoJAX Fourier (ramp) 11.97 | 1.95× | TomoJAX Fourier 13.38 | 1.75× |
| band256 | 4xv100s | tomocupy fourierrec (Parzen) 17.40 | TomoJAX Fourier (ramp) 12.81 | 1.36× | — | — |
| band256 | 1xblackwell | tomocupy fourierrec 16.98 | TomoJAX Fourier (ramp) 5.91 | 2.87× | TomoJAX Fourier 6.34 | 2.68× |
| band256 | 8xblackwell | LEAP FBP 9.00 | TomoJAX Fourier (ramp) 7.77 | 1.16× | — | — |

## Peak memory of the fastest measured configuration of each method

Cells give GPU GiB on the busiest card / host GiB for the worker processes. Each figure is the largest across the three repeats. Host memory sums the high-water marks reported by the top-level workers (the larger of self and child RSS per worker). Peaks can occur at different times, and this measure does not sum concurrent child processes. CPU gridrec uses host memory only.

### full

| Library and method | 1xv100s | 4xv100s | 1xblackwell | 8xblackwell |
|---|---:|---:|---:|---:|
| TomoJAX Fourier | 8.7 / 25.3 | 6.7 / 27.6 | 8.5 / 25.4 | 8.7 / 29.5 |
| TomoJAX Fourier (ramp) | 8.7 / 25.3 | 8.7 / 27.8 | 8.5 / 25.4 | 6.7 / 29.5 |
| TomoJAX Fourier (Shepp–Logan) | 8.7 / 25.3 | 8.2 / 27.6 | 8.6 / 25.4 | 6.6 / 29.5 |
| TomoJAX FBP | 8.6 / 26.2 | 8.6 / 28.0 | 8.6 / 26.0 | 8.6 / 29.6 |
| tomocupy fourierrec | 31.4 / 17.0 | 31.4 / 47.1 | 31.7 / 31.0 | 62.6 / 164.3 |
| tomocupy fourierrec (Parzen) | 16.0 / 14.3 | 31.4 / 48.2 | 16.2 / 15.9 | 31.7 / 90.2 |
| tomocupy linerec | 14.3 / 15.6 | 14.3 / 62.2 | 14.5 / 15.8 | 28.4 / 88.7 |
| TomoPy gridrec (40 CPU cores) | — / 72.0 | — | — / 72.3 | — |
| httomo LPRec | 28.6 / 174.8 | 28.7 / 95.7 | 85.7 / 200.2 | 17.3 / 9.6 |
| httomo FBP | 28.6 / 174.8 | 28.7 / 95.7 | 85.7 / 200.2 | 75.8 / 55.0 |
| ASTRA FBP | 0.9 / 35.2 | 0.9 / 129.9 | 1.2 / 34.7 | 1.2 / 254.9 |
| TIGRE FBP | 7.2 / 49.1 | 7.2 / 195.9 | 7.4 / 49.1 | 7.4 / 389.2 |
| LEAP FBP | 24.4 / 35.0 | 24.4 / 139.3 | 48.7 / 35.1 | 48.5 / 276.7 |
| CIL FBP | 7.2 / 49.1 | 7.2 / 196.2 | 7.4 / 49.2 | 7.3 / 389.9 |
| Nabu FBP | 29.8 / 39.6 | 29.8 / 158.5 | 86.4 / 117.5 | 29.0 / 306.5 |
| Nabu HBP | 29.8 / 39.6 | 29.8 / 158.6 | 86.4 / 117.5 | 29.0 / 306.6 |

### band256

| Library and method | 1xv100s | 4xv100s | 1xblackwell | 8xblackwell |
|---|---:|---:|---:|---:|
| TomoJAX Fourier | 6.2 / 11.4 | 6.2 / 13.1 | 6.7 / 11.6 | 6.7 / 15.4 |
| TomoJAX Fourier (ramp) | 6.2 / 11.4 | 6.2 / 13.1 | 6.6 / 11.6 | 6.7 / 15.4 |
| TomoJAX Fourier (Shepp–Logan) | 6.2 / 11.5 | 6.2 / 13.1 | 6.5 / 11.6 | 6.7 / 15.4 |
| TomoJAX FBP | 8.6 / 12.3 | 8.6 / 14.1 | 8.6 / 12.4 | 4.6 / 15.9 |
| tomocupy fourierrec | 16.0 / 10.3 | 16.0 / 24.6 | 16.2 / 13.1 | 31.7 / 64.9 |
| tomocupy fourierrec (Parzen) | 16.0 / 10.7 | 16.0 / 24.6 | 16.2 / 13.8 | 16.2 / 40.6 |
| tomocupy linerec | 14.3 / 13.5 | 14.3 / 24.6 | 14.5 / 13.4 | 14.5 / 40.5 |
| TomoPy gridrec (40 CPU cores) | — / 69.1 | — | — / 69.4 | — |
| httomo LPRec | 28.6 / 33.7 | 22.7 / 14.2 | 84.7 / 49.6 | 15.4 / 7.3 |
| httomo FBP | 28.6 / 33.7 | 20.5 / 14.2 | 75.8 / 49.6 | 12.5 / 7.3 |
| ASTRA FBP | 0.9 / 32.1 | 0.9 / 30.6 | 1.2 / 31.7 | 1.2 / 31.1 |
| TIGRE FBP | 6.7 / 46.1 | 1.9 / 47.0 | 7.0 / 46.2 | 1.4 / 49.2 |
| LEAP FBP | 23.0 / 32.8 | 11.6 / 33.6 | 45.9 / 32.8 | 6.2 / 34.8 |
| CIL FBP | 6.8 / 46.2 | 1.9 / 47.3 | 7.0 / 46.2 | 1.4 / 49.3 |
| Nabu FBP | 27.4 / 36.3 | 8.0 / 42.6 | 27.6 / 36.4 | 5.0 / 85.2 |
| Nabu HBP | 27.4 / 36.3 | 8.0 / 42.6 | 27.6 / 36.4 | 5.0 / 85.2 |


## Raw NeXus CLI, detector midpoint

The standalone command read the beamline file without the fitted 2.383-pixel center correction. Times below record output-route behavior. Their geometry differs from the calibrated head-to-head runs.

| Region | Method | 1xv100s | 4xv100s | 1xblackwell | 8xblackwell |
|---|---|---:|---:|---:|---:|
| full | fourier | 38.00 | 29.92 | 18.55 | 20.74 |
| full | fourier-ramp | 39.14 | 28.70 | 17.99 | 20.93 |
| full | fbp | 212.60 | 64.39 | 65.62 | 23.15 |
| band256 | fourier | 11.93 | 11.00 | 7.15 | 8.92 |
| band256 | fourier-ramp | 11.34 | 11.10 | 6.29 | 9.21 |
| band256 | fbp | 33.99 | 18.73 | 12.99 | 11.22 |
