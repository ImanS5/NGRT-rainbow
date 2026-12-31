from __future__ import annotations

import argparse
import json
from pathlib import Path
from astropy.io import fits
import numpy as np

BANDS = ["F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213"]
PROJECT_MANIFEST_NAME = "ngrt_project.json"


def pick_directory(title: str, initial: Path | None = None) -> Path | None:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        try:
            root.attributes("-topmost", True)
        except Exception:
            pass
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


def _load_project_manifest(master_dir: Path) -> tuple[Path | None, dict | None]:
    candidates = [master_dir / PROJECT_MANIFEST_NAME, master_dir.parent / PROJECT_MANIFEST_NAME]
    for p in candidates:
        if p.exists():
            try:
                return p, json.loads(p.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"[WARN] failed to parse {p}: {exc}")
    return None, None


def run_check(master_dir: Path, write_report: bool = False) -> dict:
    master_dir = master_dir.resolve()
    print(f"[audit] masters_dir = {master_dir}")

    manifest_path, manifest = _load_project_manifest(master_dir)
    fp_csv_info = None
    if manifest is not None:
        fp_raw = manifest.get("footprints_csv")
        fp_path = Path(fp_raw) if fp_raw else (master_dir / "footprints_resolved.csv")
        if fp_path.exists():
            n_lines = max(0, sum(1 for _ in fp_path.open("r", encoding="utf-8", errors="replace")) - 1)
            fp_csv_info = {"path": str(fp_path), "rows": n_lines}
        print(
            f"[manifest] {manifest_path.name} | scale={manifest.get('pixel_scale_arcsec', '?')}\"/px "
            f"| footprints={fp_csv_info['rows'] if fp_csv_info else 0} rows"
        )

    found_any = False
    band_reports: list[dict] = []

    for band in BANDS:
        path = master_dir / f"roman_{band}_master.fits"
        if not path.exists():
            continue
        found_any = True
        with fits.open(path, memmap=True) as hdul:
            hdr = hdul[0].header
            m = np.asarray(hdul[0].data)

        ntiles = hdr.get("NTILES", "?")
        nskys = hdr.get("NSKYS", "?")
        skycells = hdr.get("SKYCELLS", "?")
        srcroot = hdr.get("SRCROOT", "?")
        mosmode = hdr.get("MOSMODE", "?")

        fin = np.isfinite(m)
        nan_frac = float(1.0 - fin.mean())
        lt50_frac = float((fin & (m < -50)).mean()) if fin.any() else 0.0

        flat_clean = np.where(fin, m, 1e30).ravel()
        k = min(5, flat_clean.size)
        idx5 = np.argpartition(flat_clean, k - 1)[:k]
        idx5 = idx5[np.argsort(flat_clean[idx5])]
        coords = [tuple(int(v) for v in np.unravel_index(i, m.shape)) for i in idx5]
        vals = [float(m.ravel()[i]) for i in idx5]

        print(
            f"{band}: shape={m.shape} mode={mosmode} ntiles={ntiles} nskys={nskys} "
            f"skycells={skycells} src={srcroot} nan_frac={nan_frac:.6f} "
            f"lt_-50_frac={lt50_frac:.6f} min5={vals} coords={coords}"
        )

        if manifest and isinstance(manifest.get("bands"), dict) and band in manifest["bands"]:
            m_band = manifest["bands"][band]
            m_shape = tuple(m_band["shape"]) if m_band.get("shape") else None
            if m_shape and m_shape != m.shape:
                print(f"  [WARN] {band}: FITS shape {m.shape} != manifest shape {m_shape}")

        band_reports.append({
            "band": band,
            "shape": list(m.shape),
            "mosmode": str(mosmode),
            "ntiles": ntiles,
            "nskys": nskys,
            "nan_frac": nan_frac,
            "lt_-50_frac": lt50_frac,
            "min5": vals,
        })

    if not found_any:
        print(f"No roman_<BAND>_master.fits files found in: {master_dir}")

    report = {
        "masters_dir": str(master_dir),
        "manifest": str(manifest_path) if manifest_path else None,
        "footprints": fp_csv_info,
        "bands": band_reports,
    }
    if write_report:
        out_json = master_dir / "check_bad_report.json"
        out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[audit] wrote {out_json.name}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit Roman WFI band masters for NaNs, sentinels, and provenance.")
    parser.add_argument("--masters-dir", type=Path, default=None, help="Directory with band masters")
    parser.add_argument("--write-report", action="store_true", help="Write check_bad_report.json into masters_dir")
    parser.add_argument("--no-gui", action="store_true", help="Disable folder picker popup")
    args = parser.parse_args()

    master_dir = resolve_masters_dir(args.masters_dir, use_gui=not args.no_gui)
    run_check(master_dir, write_report=args.write_report)


if __name__ == "__main__":
    main()