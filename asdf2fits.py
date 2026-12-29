from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import asdf
import numpy as np
from astropy.io import fits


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


def resolve_dirs(
    input_dir: Path | None,
    out_dir: Path | None,
    use_gui: bool,
) -> tuple[Path, Path]:
    if input_dir is None and use_gui:
        input_dir = pick_directory("Select Roman WFI root folder (containing .asdf files)")
    if input_dir is None:
        raw = input("Enter Roman WFI input folder path: ").strip().strip('"')
        if not raw:
            raise SystemExit("No input directory selected.")
        input_dir = Path(raw)

    if out_dir is None and use_gui:
        picked_out = pick_directory(
            "Select output folder for band masters (Cancel = <input>/band_masters)",
            initial=input_dir,
        )
        out_dir = picked_out if picked_out is not None else (input_dir / "band_masters")
    elif out_dir is None:
        out_dir = input_dir / "band_masters"

    return input_dir, out_dir


def run_ingest(root: Path, out_dir: Path) -> None:
    groups: dict[str, list[Path]] = defaultdict(list)
    for p in sorted(root.rglob("*.asdf")):
        with asdf.open(p) as af:
            r = af.tree["roman"]
            band = str(r.get("meta", {}).get("instrument", {}).get("optical_element", "UNK"))
            groups[band].append(p)

    if not groups:
        print(f"No .asdf files found under: {root}")
        return

    out_dir.mkdir(parents=True, exist_ok=True)

    for band, paths in sorted(groups.items()):
        num = None
        den = None
        cov = None

        for p in paths:
            with asdf.open(p) as af:
                r = af.tree["roman"]
                data = np.asarray(r["data"], dtype=np.float64)
                w = np.asarray(r["weight"], dtype=np.float64) if "weight" in r else np.ones_like(data)

                valid = np.isfinite(data) & np.isfinite(w) & (w > 0)
                if not np.any(valid):
                    continue

                med0 = np.median(data[valid])
                mad = np.median(np.abs(data[valid] - med0))
                sigma = 1.4826 * mad if mad > 0 else 1.0
                floor = med0 - max(10.0 * sigma, 50.0)
                clean = valid & (data > floor)
                if not np.any(clean):
                    continue

                med = np.median(data[clean])
                sub = np.where(clean, data - med, 0.0)
                w_clean = np.where(clean, w, 0.0)

                if num is None:
                    num = np.zeros_like(data, dtype=np.float64)
                    den = np.zeros_like(data, dtype=np.float64)
                    cov = np.zeros(data.shape, dtype=np.int16)

                num += sub * w_clean
                den += w_clean
                cov += clean.astype(np.int16)

        if num is None:
            continue

        master = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan).astype(np.float32)

        hdu = fits.PrimaryHDU(master)
        hdu.header["BAND"] = band
        hdu.header["NTILES"] = len(paths)
        hdu.header["BUNIT"] = "sub_med_adu_or_mjysr"
        hdu.writeto(out_dir / f"roman_{band}_master.fits", overwrite=True)

        cov_hdu = fits.PrimaryHDU(cov)
        cov_hdu.writeto(out_dir / f"roman_{band}_cov.fits", overwrite=True)

        print(f"Wrote {band} from {len(paths)} tiles -> nan_frac={np.mean(~np.isfinite(master)):.6f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest Roman WFI .asdf tiles into master FITS.")
    parser.add_argument("--input-dir", type=Path, default=None, help="Root folder with .asdf tiles")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output folder for band_masters")
    parser.add_argument("--no-gui", action="store_true", help="Disable folder picker popups")
    args = parser.parse_args()

    input_dir, out_dir = resolve_dirs(args.input_dir, args.out_dir, use_gui=not args.no_gui)
    run_ingest(input_dir, out_dir)


if __name__ == "__main__":
    main()