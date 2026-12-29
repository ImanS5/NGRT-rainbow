# Roman WFI Tools

Small Python tools for ingesting Roman Wide Field Instrument (WFI) ASDF products, building FITS band masters, auditing those masters, and creating interactive multiband image exports.

The repository currently consists of standalone scripts and is experimental. Run scripts from a checkout; it is not yet installable as a Python package.

## Tools

| Script | Purpose |
| --- | --- |
| `asdf2fits.py` | Recursively discovers `.asdf` files, identifies bands and skycells, deduplicates identical files by digest by default, and writes FITS band masters and coverage maps. |
| `check_bad.py` | Reports basic finite-value, low-value, coverage, and provenance statistics for standard band-master FITS files. |
| `ngrt-wfi-image_builder.py` | Opens available band masters in an interactive viewer and exports tone-mapped float32 RGB TIFFs with JSON parameter sidecars. |

## Requirements

Python 3.10 or newer and the script dependencies:

```powershell
python -m pip install asdf astropy matplotlib numpy reproject roman-datamodels scipy tifffile
```

`tifffile` is used when exporting from the viewer. The repository's `pyproject.toml.txt` is reference metadata, not a standard `pyproject.toml`; package installation and its configured `roman-wfi` entry point are not currently set up.

## Typical workflow

### 1. Build FITS masters

```powershell
python .\asdf2fits.py --input-dir "D:\Roman\downloads" --out-dir "D:\Roman\band_masters" --mode auto --no-gui
```

`--mode auto` writes a single-frame master for a band with one usable tile and uses the mosaic path when a band has multiple tiles. Successful WCS mosaics are reprojected onto a shared canvas and include pairwise overlap background leveling. If WCS reprojection is unavailable or incomplete, the script warns and writes per-skycell fallback products instead of combining those tiles by array index.

The default output names are `roman_<BAND>_master.fits` and `roman_<BAND>_cov.fits`. Per-skycell fallback files include the skycell in their names. FITS headers record fields such as `MOSMODE`, `NTILES`, `NSKYS`, `SKYCELLS`, and `SRCROOT`. Masters are stored as float32 without display clipping; mosaicking can still reproject and background-level tile values.

Useful ingest options:

- `--mode auto|single|mosaic`
- `--pixel-scale 0.11` — output mosaic pixel scale in arcseconds
- `--no-dedup` — retain duplicate files rather than deduplicating by digest

### 2. Audit master files

```powershell
python .\check_bad.py --masters-dir "D:\Roman\band_masters" --no-gui
```

The audit prints shape, tile/skycell provenance, NaN fraction, fraction below -50, and the five lowest finite values with their coordinates. It is a diagnostic aid, not a scientific validation suite.

### 3. View bands and export an image

```powershell
python .\ngrt-wfi-image_builder.py --masters-dir "D:\Roman\band_masters" --out-dir "D:\Roman\exports" --color-space srgb --max-union-dim 8192 --no-gui
```

The viewer aligns available standard `roman_<BAND>_master.fits` files using their celestial WCS when present. It offers linear, asinh, MTF, GHS, and log stretches, plus sRGB, Display P3, and Rec. 2020 color spaces. Use the interactive Export control to write a tone-mapped RGB TIFF and a JSON sidecar containing the export settings. These are visualization products, not scientific FITS masters.

The viewer's `--max-union-dim` option limits the width and height of the aligned canvas; its default is 8192 pixels. Per-skycell fallback filenames are not loaded as standard band masters by the viewer.

Omit directory options to use the folder pickers. With `--no-gui`, omitted paths are requested in the terminal.

## Current limitations

- Full-scale mosaic output should be checked on the target dataset; this repository does not include an automated end-to-end test suite.
- WCS and overlap quality are dataset-dependent. Review warnings, `MOSMODE`, coverage maps, and seams before using a mosaic for analysis.
- The scripts load substantial image arrays into memory; large multi-tile datasets may require considerable RAM.
- The package metadata and console entry point need to be made consistent with the current standalone-script layout before packaging.

See [INTENT.md](./INTENT.md) for the project's design goals and guardrails.
