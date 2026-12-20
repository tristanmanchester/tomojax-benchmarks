# Input data

CPU replay uses only the saved statistics and manifests in this repository. A new measurement needs the inputs below. Obtain scans from their providers under the applicable access terms. No raw frames, reconstructed image crops, fitted volumes or detector calibration arrays are distributed here.

## Rotation centre

The [frozen manifest](centers/manifest.json) records the seeds, geometry, expected shifts, source descriptions and SHA-256 digest of each input file. The [synthetic plan](centers/plan.json) has 24 scans from each of five forward models. The [real plan](centers/real.json) has 22 Diamond DIAD acquisitions, one I13 scan and an APS 2-BM example. Each acquisition contributes one uncropped reference and four crops.

The 240 entries per library therefore cover 120 planted axes, 24 uncropped references and 96 crop tests. A crop removing `left` and `right` columns should move the fitted centre by `(left - right) / 2` pixels. This measures consistency. An absolute error requires an independent axis reference.

To rebuild the inputs, [heldout.py](../benchmarks/comparisons/heldout.py) needs the DIAD NeXus files with their external links, 32-row corrected DIAD bands, and these files under `$C/heldout/sources/`.

- `aps-test_data.h5` is the APS 2-BM tomocupy example in Data Exchange layout. The real crop test uses rows 7 through 14.
- `i13-159815.npz` contains corrected detector rows 1076 through 1083 as `proj` and the angles in degrees as `angles`.

The synthetic scans use measured flats, darks and stripes. Replaying the seeded plan alone cannot regenerate those pixels. [heldout_run.py](../benchmarks/comparisons/heldout_run.py) verifies the input bytes against the chosen manifest before fitting. Keep a new manifest separate if rendering changes the bytes.

## Reconstruction and alignment

| Acquisition | What a fresh run needs |
|---|---|
| Diamond K11 52544 | `$NEXUS/k11-52544.nxs` and its linked detector file. The geometry is 8,000 views of 2,160 × 2,560 pixels at 0.54 µm. The matched disk phantom also uses the recorded angles. |
| Diamond I13 159815 | `$DATA/i13/159815.nxs` and the Savu ASTRA reference. The [driver](../benchmarks/real/real_scans.py) takes row 1080 and columns 441 through 1871. The [scorer](../benchmarks/real/i13_score.py) compares in physical units without rescaling or registration. |
| Diamond I12 rock and K11 laminography | The driver reads `$DATA/i12/full_rows1048-1111.nxs`, `$DATA/k11/k11-54013.nxs` and `$DATA/k11/k11-67208_binned.nxs`. These are prepared inputs. The pose benchmark separately reads native-pitch `$NEXUS/k11-54013.nxs`. |
| CWI walnuts | Start at [Der Sarkissian et al., Walnut 1](https://zenodo.org/records/2686726). For rc20 use `$W/data/walnut/Walnut1` with the projections, geometry files and AGD reference. The separate real-scan driver looks under `$DATA/walnuts/Walnut1`. The [collection driver](https://github.com/tristanmanchester/tomojax/blob/v1.0.0/bench/walnut_collection.py) documents the 42-specimen acquisition and download procedure. |
| Antikythera A6 | Public Harvard Dataverse archive ([Gibson, 2018](https://doi.org/10.7910/DVN/UCXZWU), CC BY; X-ray data courtesy X-Tek Systems / Nikon Metrology, 2005; see [Pakzad et al., 2018](https://doi.org/10.1371/journal.pone.0207430)). Uses the ten "REN & CORR plus 25" archives (2,956 varying 2,048 × 2,048 projections after discarding 26 constant placeholder frames). |

The analytic cone, laminography, Fourier response and half-acquisition phantoms require no experimental images. The full-size rc6 ellipsoid uses the walnut geometry cache.
