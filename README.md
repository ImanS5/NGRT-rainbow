# Nancy Grace Roman Telescope Rainbow

**Roman Telescope Rainbow** is an experimental, mosaic-aware false-color imaging workflow for the Nancy Grace Roman Space Telescope's Wide Field Instrument (WFI). It turns WFI imaging-filter products into traceable FITS masters, then maps multiple supported filter bands into a customizable visible-color image instead of assigning only three inputs to red, green, and blue.

The project takes inspiration from the multi-filter image-making tradition associated with Hubble, but is designed around Roman WFI bandpasses and mosaics. The “rainbow” is a synthetic visualization: discrete measurements through different filters are assigned colors to create a continuous-looking spectral progression. It is not a direct-color photograph, a continuous spectrum, or a claim that near-infrared light is visible to the eye.

## Scope: Roman WFI imaging filters

The current Rainbow mapping is limited to these eight WFI imaging filters:

`F062`, `F087`, `F106`, `F129`, `F146`, `F158`, `F184`, and `F213`.

STScI describes seven of these as broad-band imaging filters and F146 as the wide filter. In the current viewer, F146 also contributes adjustable tinted luminance. The project's mapping uses the filters' wavelength ordering and configured band properties to assign colors; it does not yet integrate the official throughput curves with `synphot`. Prism and grism spectroscopy, the dark position, and other Roman data products are not currently interpreted as Rainbow image bands.

The filter curves and element descriptions are documented in [STScI's WFI Optical Elements reference](https://roman-docs.stsci.edu/roman-instruments/the-wide-field-instrument/observing-with-the-wfi/wfi-optical-elements). Treat the rendering as a deliberate false-color encoding informed by those bandpasses, not as a unique physically mandated color palette.

## Workflow

1. Choose a target and sky region in the [MAST archive](https://mast.stsci.edu/), download the Roman WFI imaging ASDF products, and unzip them into an input directory.
2. Build FITS band masters and coverage maps:

   ```powershell
   python .\asdf2fits.py --input-dir "D:\Roman\downloads" --out-dir "D:\Roman\band_masters" --mode auto --no-gui
   ```

3. Audit the generated FITS masters:

   ```powershell
   python .\check_bad.py --masters-dir "D:\Roman\band_masters" --no-gui
   ```

   `check_bad.py` audits the FITS outputs, not the downloaded ASDF files. It reports shapes, tile and skycell provenance, NaN fraction, fraction below -50, and low-value samples. It is a diagnostic aid, not a complete validation suite.

4. Build a multiband view and export a display image:

   ```powershell
   python .\ngrt-wfi-image_builder.py --masters-dir "D:\Roman\band_masters" --out-dir "D:\Roman\exports" --color-space srgb --max-union-dim 8192 --no-gui
   ```

   The viewer writes a tone-mapped float32 RGB TIFF and a JSON sidecar with the display settings. The TIFF can then be refined in [Darktable](https://www.darktable.org/) as a separate image-delivery step. Darktable is not part of this repository, and the TIFF is not a substitute for the FITS master.

Omit directory options to use the folder pickers. With `--no-gui`, omitted paths are requested in the terminal.

## The three scripts

| Script | Purpose |
| --- | --- |
| `asdf2fits.py` | Recursively discovers `.asdf` files, identifies supported bands and skycells, deduplicates identical files by digest by default, and writes FITS masters and weight-coverage maps. |
| `check_bad.py` | Prints basic numerical and provenance diagnostics for standard `roman_<BAND>_master.fits` files. |
| `ngrt-wfi-image_builder.py` | Aligns available band masters, provides interactive stretch and color controls, and exports TIFF plus JSON settings. |

`asdf2fits.py --mode auto` writes a single-frame master for a band with one usable tile and uses the mosaic path when a band has multiple tiles. Successful WCS mosaics are reprojected onto a shared canvas and include pairwise overlap background leveling. If WCS reprojection is unavailable or incomplete, the script warns and writes per-skycell fallback products instead of combining those tiles by array index.

Default products are `roman_<BAND>_master.fits` and `roman_<BAND>_cov.fits`; fallback names include the skycell. FITS headers record provenance such as `MOSMODE`, `NTILES`, `NSKYS`, `SKYCELLS`, and `SRCROOT`. The masters are float32 and not display-clipped, but reprojection and overlap background leveling can affect mosaic values.

The viewer offers linear, asinh, MTF, GHS, and log stretches and sRGB, Display P3, and Rec. 2020 color-space renderings. These choices affect rendered pixel values; the current TIFF export does not embed an ICC profile. `--max-union-dim` limits each aligned-canvas dimension (default: 8192). Per-skycell fallback filenames are not loaded as standard band masters by the viewer.

## Known issue: mosaic appearance

Single-sector images have appeared dustier and crisper than stacked mosaics, while mosaics can look less vibrant. The cause is not yet established, and this is not considered solved. Reprojection, overlap background leveling, weighted stacking, viewer background handling, per-band scaling, and display-profile conversion are all stages to compare using the same source data and viewer settings.

## Requirements and packaging status

Python 3.10 or newer and the script dependencies:

```powershell
python -m pip install asdf astropy matplotlib numpy reproject roman-datamodels scipy tifffile
```

`tifffile` is used when exporting from the viewer. The repository currently consists of standalone scripts and is not installable as a Python package. `pyproject.toml.txt` is reference metadata, not a standard `pyproject.toml`; its configured `roman-wfi` entry point is not implemented in the current source layout.

## Credits and references

- Roman WFI observations are obtained through [MAST](https://mast.stsci.edu/).
- Filter names and bandpass context come from [STScI's WFI Optical Elements documentation](https://roman-docs.stsci.edu/roman-instruments/the-wide-field-instrument/observing-with-the-wfi/wfi-optical-elements), which also links the [Roman Space Telescope Technical Information Repository v1.2](https://github.com/RomanSpaceTelescope/roman-technical-information/tree/v1.2).
- ASDF model handling uses STScI's [`roman_datamodels`](https://github.com/spacetelescope/roman_datamodels) project, described by its maintainers as “Datamodel support for the roman calibration pipeline.”

Roman Telescope Rainbow is an independent project and is not an official NASA, STScI, or MAST product.

See [INTENT.md](./INTENT.md) for the project's goals, scientific guardrails, and next steps.
