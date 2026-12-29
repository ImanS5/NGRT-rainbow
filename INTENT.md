# Project Intent

## Goal

Provide a transparent Roman WFI workflow that turns ASDF observations into traceable FITS band masters, then offers separate tools for basic auditing and visual exploration. Support both individual frames and multi-tile, multi-skycell datasets without silently aligning unrelated images by array index.

## Design principles

- **Keep ingestion and display separate.** `asdf2fits.py` creates FITS science and coverage products. The interactive viewer applies display transforms and writes RGB TIFFs; it does not replace or edit the FITS masters.
- **Prefer celestial coordinates for mosaics.** When WCS is available, tiles are reprojected to a shared canvas. If reprojection is missing or incomplete, report the problem and write per-skycell fallback products rather than silently treating pixel indices as sky alignment.
- **Preserve provenance and coverage.** Master headers record source and tile/skycell details, and each master has a corresponding weight-coverage map.
- **Keep science products distinct from display products.** FITS masters are float32 and not display-clipped. Mosaic processing may reproject data and apply pairwise overlap background leveling. Viewer exports are tone-mapped RGB images and should not be used as scientific masters.
- **Make diagnostics explicit.** Warnings and audit output should help users identify missing WCS, failed reprojections, non-finite pixels, suspicious low values, and incomplete provenance.

## Current state and validation

The scripts implement recursive ASDF discovery, digest-based deduplication, single-frame and WCS-mosaic paths, per-skycell fallback output, coverage FITS files, a master-file audit, and an interactive multiband viewer. This describes implemented code, not a guarantee that every dataset has been validated.

Before relying on a new dataset, check the ingest log for reprojection warnings, inspect `MOSMODE` and other provenance headers, review coverage and NaN statistics, and visually inspect overlap seams. The audit script is a quick diagnostic; it does not establish scientific correctness.

## Follow-up direction

- Add focused tests for deduplication, single-frame routing, WCS mosaics, and FITS headers.
- Validate the WCS-mosaic path end-to-end on representative data.
- Reduce peak memory for large datasets if measurements show it is needed.
- Finish the packaging layout and dependency metadata before advertising an installable CLI.
