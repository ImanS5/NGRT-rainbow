# Project Intent: Nancy Grace Roman Telescope Rainbow

## Purpose

Build a distinctive, mosaic-aware false-color imaging workflow for the Nancy Grace Roman Space Telescope's Wide Field Instrument (WFI). Rainbow's central goal is to let users assign visible colors to more than three imaging bands, with that assignment informed by the ordering and properties of the WFI spectrophotometric bandpasses.

The visual approach is inspired by the multi-filter outreach imagery associated with Hubble, adapted for Roman's WFI imaging filters spanning visible-red through near-infrared wavelengths and for data assembled across multiple skycells. The result is intentionally synthetic: filter measurements are mapped into visible color to make a spectral “rainbow.” It is not a continuous spectrum or a reconstruction of what a human eye would see.

## Supported filter scope

The current renderer supports only the eight WFI imaging filters:

`F062`, `F087`, `F106`, `F129`, `F146`, `F158`, `F184`, and `F213`.

The STScI [WFI Optical Elements documentation](https://roman-docs.stsci.edu/roman-instruments/the-wide-field-instrument/observing-with-the-wfi/wfi-optical-elements) describes seven broad-band imaging filters and the wide F146 filter, and provides effective-area curves. The present implementation uses configured wavelength, width, and role values to create its color assignment; it does not yet calculate colors by integrating the official throughput curves. The viewer currently treats F146 as a tinted-luminance contributor with adjustable shelf and luminance controls. Prism/grism spectra and other Roman products are outside the current image-band workflow.

## User workflow

1. Select a target and sky area in MAST, download the Roman WFI imaging ASDF products, and place them in a project input directory.
2. Run `asdf2fits_fast.py` (recommended) to discover files recursively, deduplicate identical inputs, and create FITS masters and coverage maps.
3. Optionally run `check_bad.py` on the generated masters to review basic numerical and provenance diagnostics. It does not audit the source ASDF files or certify scientific validity.
4. Open the masters in `ngrt-wfi-image_builder.py`, adjust the multiband mapping and display, and export a TIFF with a JSON settings sidecar.
5. Optionally refine that display export in Darktable for delivery. Darktable is a downstream application, not part of the scientific ingest path.

## Scientific and visual guardrails

- **Do not conflate color with measured visible light.** The filter-to-color mapping is an explicit visualization choice. Preserve enough metadata to reproduce it and explain the mapping to viewers.
- **Keep filters and coverage explicit.** Handle each supported WFI band according to its bandpass role; use coverage and WCS information rather than assuming equal array indices imply equal sky positions.
- **Prefer WCS mosaicking.** Reproject tiles onto a common sky canvas where possible. If reprojection is unavailable or incomplete, report it and fall back per skycell rather than silently combining unrelated sky positions.
- **Keep data products distinct.** FITS masters and coverage maps are for scientific inspection; tone-mapped RGB TIFFs are for visualization and delivery. Do not overwrite or treat display exports as scientific masters.
- **Make color delivery explicit.** The viewer can render in sRGB, Display P3, or Rec. 2020, but the current TIFF export does not embed an ICC profile. Verify or add profile metadata as part of the delivery workflow rather than assuming the pixel values are self-describing.
- **Preserve provenance and surface errors.** Keep source, band, skycell, tile count, mosaic mode, and coverage information visible. Warnings and audit output should make missing WCS, failed reprojection, and non-finite data apparent.
- **Separate intended processing from accidental math.** Document effects such as overlap background leveling; measure their impact before changing the science coadd or interpreting a visual difference as lost data.

## Current issue: mosaics look different

Users have observed that a crisp, dusty single-sector image can look less dusty and less vibrant after stacking. The source of this change has not been isolated. It may involve one or more of reprojection, overlap background leveling, weighted coaddition, background repair, per-band normalization/stretch, the band-to-color mapping, or output color-profile conversion.

Treat this as an open investigation, not a resolved defect. Compare a single sector and its mosaic with identical viewer settings; inspect intermediate FITS products and coverage; and vary one processing stage at a time. Protect low-surface-brightness structure and keep changes to the processing math intentional and reviewable.

## Current implementation and next steps

The repository has standalone scripts for recursive ASDF discovery, digest deduplication, single-frame and WCS-mosaic paths, per-skycell fallback output, coverage FITS files, basic master auditing, and interactive multiband viewing. The ingest writes float32 masters without display clipping, but mosaic reprojection and pairwise overlap background leveling can change values. Full-scale behavior still needs validation against representative datasets.

Priorities:

- Validate WCS mosaics, coverage, overlap seams, dust/low-contrast retention, and color vibrancy on representative data.
- Add tests for deduplication, single-frame routing, WCS mosaics, fallback behavior, and FITS provenance.
- Compare current wavelength/width color assignment with the official bandpass curves and make the rationale reproducible.
- Measure peak memory and add streaming or chunking if larger mosaics require it.
- Align packaging metadata and the console entry point with the actual source layout before advertising package installation.

## Credits

Roman observations are accessed through [MAST](https://mast.stsci.edu/). The WFI filter descriptions and effective-area reference are from [STScI's Roman user documentation](https://roman-docs.stsci.edu/roman-instruments/the-wide-field-instrument/observing-with-the-wfi/wfi-optical-elements). This code uses STScI's [`roman_datamodels`](https://github.com/spacetelescope/roman_datamodels) for ASDF model access; its repository describes itself as “Datamodel support for the roman calibration pipeline.” Roman Telescope Rainbow is independent and is not an official NASA, STScI, or MAST project.