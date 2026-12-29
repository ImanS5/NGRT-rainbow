from __future__ import annotations

import argparse
from pathlib import Path
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np

BANDS = ["F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213"]


def pick_directory(title: str, initial: Path | None = None) -> Path | None:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askdirectory(
            title=title,
            initialdir=str(initial) if initial and initial.exists() else None,
        )
        root.destroy()
        return Path(selected) if selected else None
    except Exception:
        return None


def resolve_masters_dir(masters_dir: Path | None, use_gui: bool) -> Path:
    if masters_dir is None and use_gui:
        masters_dir = pick_directory("Select band_masters folder (roman_<BAND>_master.fits)")
    if masters_dir is None:
        raw = input("Enter masters directory path: ").strip().strip('"')
        if not raw:
            raise SystemExit("No masters directory selected.")
        masters_dir = Path(raw)
    return masters_dir


def _wcs_scale_arcsec(header: fits.Header) -> str:
    try:
        w = WCS(header, relax=True).celestial
        if w.has_celestial:
            scales = w.proj_plane_pixel_scales()
            arcsec = float(np.mean([s.to_value("arcsec") for s in scales]))
            return f"{arcsec:.4f}\"/px"
    except Exception:
        pass
    return "no_wcs"


def run_check(master_dir: Path) -> None:
    print(f"[audit] masters_dir = {master_dir.resolve()}")
    found_any = False
    for band in BANDS:
        path = master_dir / f"roman_{band}_master.fits"
        if not path.exists():
            continue
        found_any = True
        with fits.open(path) as hdul:
            hdr = hdul[0].header
            m = np.asarray(hdul[0].data)

        ntiles = hdr.get("NTILES", "?")
        nskys = hdr.get("NSKYS", "?")
        skycells = hdr.get("SKYCELLS", "?")
        srcroot = hdr.get("SRCROOT", "?")
        mosmode = hdr.get("MOSMODE", "?")
        scale_str = _wcs_scale_arcsec(hdr)

        fin = np.isfinite(m)
        flat_clean = np.where(fin, m, 1e30).ravel()
        k = min(5, flat_clean.size)
        idx5 = np.argpartition(flat_clean, k - 1)[:k]
        idx5 = idx5[np.argsort(flat_clean[idx5])]
        coords = [tuple(int(v) for v in np.unravel_index(i, m.shape)) for i in idx5]
        vals = [float(m.ravel()[i]) for i in idx5]

        print(
            f"{band}: shape={m.shape} scale={scale_str} mode={mosmode} "
            f"ntiles={ntiles} nskys={nskys} skycells={skycells} src={srcroot} "
            f"nan_frac={1 - fin.mean():.6f} lt_-50_frac={(fin & (m < -50)).mean():.6f} "
            f"min5={vals} coords={coords}"
        )

    if not found_any:
        print(f"No roman_<BAND>_master.fits files found in: {master_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Roman WFI band masters for NaNs, scale, mode, and provenance.")
    parser.add_argument("--masters-dir", type=Path, default=None, help="Directory with band masters")
    parser.add_argument("--no-gui", action="store_true", help="Disable folder picker popup")
    args = parser.parse_args()

    master_dir = resolve_masters_dir(args.masters_dir, use_gui=not args.no_gui)
    run_check(master_dir)


if __name__ == "__main__":
    main()
