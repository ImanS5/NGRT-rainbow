# NGRT-rainbow System Requirements & Performance Baseline

This document defines the software, hardware, memory, and storage requirements for running the **NGRT-rainbow** Roman WFI mosaicking and ROYGBIV rendering pipeline, based on measured benchmarks across Orion (M42) and Large Magellanic Cloud (LMC) datasets.

---

## 1. Software & Runtime Environment

* **Python:** Python 3.13 (tested on Windows via `Python313\python.exe`).
* **Core Dependencies (Ingest — `asdf2fits_fast_2.py`):**
  * `asdf`
  * `astropy`
  * `numpy`
  * `pandas`
  * `reproject`
  * `roman_datamodels`
  * `astroquery` *(optional, required only for MAST URI downloads)*
* **Core Dependencies (Viewer/Editor — `ngrt-wfi-image_builder.py`):**
  * `numpy`
  * `astropy`
  * `matplotlib`
  * `reproject`
  * `scipy` (`distance_transform_edt`, `gaussian_filter`)
  * `tifffile` *(for `float32` RGB TIFF export)*
* **GUI Dialogs:** `tkinter` (Python standard library; optional with `--no-gui` CLI fallback).

---

## 2. Hardware Requirements

| Tier | CPU | RAM | Storage | Notes |
| --- | --- | --- | --- | --- |
| **Minimum** *(single-band / small mosaic)* | 4+ cores | **16 GB** | SSD (20+ GB free) | Suitable for Orion-scale runs (~29 tiles, ~59.5 Mpx) or downsampled previews (`--max-union-dim 4096`). |
| **Recommended** *(8-band LMC-scale, current code)* | 8–14 threads | **32 GB** | NVMe SSD (50–100+ GB free) | Completes 8×55 tiles cleanly; keep 12–16 GB free before launching the viewer at full resolution. |
| **Workstation** *(parallel bands)* | 12+ cores | **64 GB** | Fast NVMe SSD (200+ GB free) | Supports `band_workers > 1` on `8116 × 8205` canvases without hitting swap. |
| **GPU** | Not required | — | — | Current pipeline is CPU-only (`reproject_interp` + `numpy`/`scipy`). |

---

## 3. Memory Budget (`8116 × 8205` / `8104 × 8192`, 8 Bands)

### Ingest (`asdf2fits_fast_2.py`, `band_workers=1`)
* Holds three `float64` accumulators (`num`, `den`, `cov`) per band: **~1.6 GB per band** at `8116 × 8205` (~66.59 Mpx).
* Running `band_workers > 1` multiplies memory usage linearly across processes.

### Viewer/Editor (`ngrt-wfi-image_builder.py`, 8 Bands)
* Raw FITS load (`float32`): **~2.12 GB**
* Post-heal `raw_bands` (`float32`): **~2.12 GB**
* `valid_footprints` (`bool`): **~0.53 GB**
* `preview_bands` (`stride=6`): **~0.06 GB**
* `Export f32` peak (`stretched` + `float64` RGB/luma + `float32` output): **~5.05 GB additional**
* **Practical guideline:** Ensure at least **12–16 GB of free RAM** before launching the viewer with `--max-union-dim 8192`.

---

## 4. Storage & Project Layout

* **Inputs:**
  * Roman WFI `.asdf` science tiles (`_coadd.asdf` preferred; `_cal.asdf` optional).
  * Optional MAST `MANIFEST.HTML` (for automated fetching).
  * Optional `MAST Footprints-selection.csv` (`;` delimited, for spatial ordering and program lookup).
* **Outputs (per band):**
  * `roman_<BAND>_master.fits` + `roman_<BAND>_cov.fits` (`float32`, ~266 MB each at `8116 × 8205`).
  * Full 8-band set + coverage maps: **~4.26 GB total**.
* **Exports:**
  * `float32` RGB TIFF (~797 MB at `8104 × 8192 × 3`) + `.json` recipe sidecar.

---

## 5. Measured Performance Baselines

### Cross-Run Comparison (Orion vs. Full LMC)

| Run | Tiles | Canvas Size | Mean / Tile | Speed (`s / Mpx / tile`) | Throughput (tiles/hr) | Projected Time (440 Tiles) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Original** *(Orion, `cal`+`coadd`)* | 29 | 59.45 Mpx | 122.9s | 2.067 | 29.3 | **15.02 hr** |
| **Fast Iter 1** *(Orion, 14t)* | 29 | 59.45 Mpx | 78.4s | 1.319 | 45.9 | **9.59 hr** |
| **Full LMC** *(8 bands, actual)* | 440 | 66.59 Mpx | 16.7s | 0.250 | 216.0 | **2.04 hr** reproj *(2.14 hr wall-clock)* |

* **Original → Fast Iter 1:** **1.57× faster** per tile.
* **Fast Iter 1 → Full LMC:** **4.71× faster** per tile (**5.27× faster** normalized for canvas size).
* **Original → Full LMC:** **7.37× faster** per tile (**8.26× faster** normalized for canvas size).

### Full LMC Per-Band Breakdown (`8116 × 8205`, 55 Tiles / Band)

| Band | Canvas Mode | Total Time (s) | Mean / Tile (s) | Median / Tile (s) | Range (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| **F062** | `FRESH` | 952.7 | 17.32 | 11.3 | 9.4–36.1 |
| **F087** | `PRIOR_REUSED` | 1082.7 | 19.69 | 14.1 | 10.2–38.7 |
| **F106** | `PRIOR_REUSED` | 875.5 | 15.92 | 10.2 | 9.1–32.3 |
| **F129** | `PRIOR_REUSED` | 1027.9 | 18.69 | 11.0 | 9.7–37.1 |
| **F146** | `PRIOR_REUSED` | 987.9 | 17.96 | 12.9 | 9.3–37.3 |
| **F158** | `PRIOR_REUSED` | 855.3 | 15.55 | 9.2 | 8.9–36.9 |
| **F184** | `PRIOR_REUSED` | 779.6 | 14.17 | 9.3 | 9.1–25.1 |
| **F213** | `PRIOR_REUSED` | 770.1 | 14.00 | 9.2 | 8.9–24.1 |

* **Total tile reprojection time:** 7,331.7s
* **Total wall-clock time:** 7,709.5s (~2.14 hr)
* **Non-tile overhead** *(I/O, FITS writes, GC, startup)*: ~377.8s (~4.9%)

---

## 6. Planned Optimization Roadmap

1. **Skip Redundant Viewer Reprojection:** Bypass `find_optimal_celestial_wcs` + `reproject_interp` on startup when `roman_<BAND>_master.fits` headers already share the `PRIOR_REUSED` union WCS.
2. **Chunked / Striped Export:** Process `compose_raw_rgb` in row stripes during `Export f32` to cut peak RAM spikes.
3. **Preview-First Caching:** Store healed, subsampled preview arrays under `_viewer_cache/` for near-instant editor launches.
4. **Siril-Style Project Home Folder:** Auto-discover `*.csv` footprint/program lookups, `MANIFEST*.html`, and `*.asdf` files from a single project root directory.
5. **Global Overlap-Graph Solver:** Replace sequential pairwise median offsets with a sparse least-squares overlap solver to eliminate subtle seam steps on dense nebulosity.