from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gc
import hashlib
import os
from pathlib import Path
import re
import time

import asdf
import astropy.units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
from reproject import reproject_interp
import roman_datamodels as rdm

try:
    import psutil
except ImportError:
    psutil = None

KNOWN_BANDS = {"F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213"}


@dataclass
class TileRecord:
    path: Path
    band: str
    skycell: str
    shape: tuple[int, int]
    data: np.ndarray
    weight: np.ndarray
    wcs: object | None
    digest: str


def detect_system_resources(
    max_workers: int | None = None,
    ram_fraction: float = 0.65,
) -> tuple[int, int, str]:
    cpu_count = os.cpu_count() or 4
    if max_workers is None or max_workers <= 0:
        # Leave headroom for OS/GUI while utilizing multi-core CPU strongly
        workers = max(1, min(cpu_count - 2 if cpu_count > 4 else cpu_count, 16))
    else:
        workers = max(1, min(int(max_workers), cpu_count))

    if psutil is not None:
        vm = psutil.virtual_memory()
        avail_bytes = int(vm.available)
        budget_bytes = int(max(512 * 1024**2, avail_bytes * ram_fraction))
        ram_info = f"{vm.available / 1024**3:.1f}/{vm.total / 1024**3:.1f} GB avail"
    else:
        budget_bytes = int(4 * 1024**3)
        ram_info = "unknown (install psutil for dynamic RAM budgeting)"

    return workers, budget_bytes, ram_info


def _meta_get(meta: object, *keys: str) -> object:
    cur = meta
    for key in keys:
        if cur is None:
            return None
        if isinstance(cur, dict):
            cur = cur.get(key)
        else:
            cur = getattr(cur, key, None)
    return cur


def _extract_skycell_from_name(path: Path) -> str:
    for part in path.stem.split("_"):
        if "m" in part and ("x" in part or "y" in part):
            return part
    return "unknown"


def _file_digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def _to_float32_array(obj: object) -> np.ndarray:
    if hasattr(obj, "mask") and hasattr(obj, "data"):
        arr = np.asarray(obj.data, dtype=np.float32)
        mask = np.asarray(obj.mask, dtype=bool)
        if mask.shape == arr.shape:
            arr = np.where(mask, np.nan, arr)
        return arr
    return np.asarray(obj, dtype=np.float32)


def _extract_band_from_tree(path: Path, roman_tree: object) -> str:
    if isinstance(roman_tree, dict):
        meta = roman_tree.get("meta")
        opt = _meta_get(meta, "instrument", "optical_element")
        if opt and str(opt).strip().upper() in KNOWN_BANDS:
            return str(opt).strip().upper()
    m = re.search(r"_(f(?:062|087|106|129|146|158|184|213))(?:_|\.|$)", path.stem, re.I)
    return m.group(1).upper() if m else "UNK"


def load_tile(path: Path) -> TileRecord | None:
    wcs_obj = None
    band = "UNK"
    skycell = "unknown"
    data = None
    weight = None

    try:
        with rdm.open(path) as model:
            meta = getattr(model, "meta", None)
            wcs_obj = _meta_get(meta, "wcs")
            cand_band = str(_meta_get(meta, "instrument", "optical_element") or "").strip().upper()
            if cand_band in KNOWN_BANDS:
                band = cand_band
            cand_sky = (
                _meta_get(meta, "wcsinfo", "skycell")
                or _meta_get(meta, "coadd_info", "skycell")
                or getattr(wcs_obj, "name", None)
            )
            if cand_sky:
                skycell = str(cand_sky)
            raw_data = getattr(model, "data", None)
            raw_weight = getattr(model, "weight", None)
            if raw_data is not None:
                data = _to_float32_array(raw_data)
                weight = (
                    _to_float32_array(raw_weight)
                    if raw_weight is not None
                    else np.ones_like(data, dtype=np.float32)
                )
    except Exception as exc:
        print(f"  [WARN] rdm open failed for {path.name}: {exc}")

    if data is None or band == "UNK" or wcs_obj is None:
        try:
            with asdf.open(path, memmap=False) as af:
                r = af.tree.get("roman")
                if isinstance(r, dict):
                    if band == "UNK":
                        band = _extract_band_from_tree(path, r)
                    meta = r.get("meta")
                    if wcs_obj is None:
                        wcs_obj = _meta_get(meta, "wcs")
                    if data is None and "data" in r:
                        data = _to_float32_array(r["data"])
                        raw_weight = r.get("weight")
                        weight = (
                            _to_float32_array(raw_weight)
                            if raw_weight is not None
                            else np.ones_like(data, dtype=np.float32)
                        )
        except Exception as exc:
            print(f"  [WARN] asdf open failed for {path.name}: {exc}")
            if data is None:
                return None

    if skycell == "unknown":
        skycell = _extract_skycell_from_name(path)

    if data is None or weight is None:
        print(f"  [WARN] skipping {path.name}: missing data or weight")
        return None

    if data.ndim != 2 or weight.shape != data.shape:
        print(f"  [WARN] skipping {path.name}: invalid shape {data.shape}")
        return None

    bad_w = ~np.isfinite(weight) | (weight <= 0.0) | ~np.isfinite(data)
    weight_clean = np.where(bad_w, np.float32(0.0), weight)
    data_clean = np.where(np.isfinite(data), data, np.float32(np.nan))
    if not np.any(weight_clean > 0.0):
        print(f"  [WARN] skipping {path.name}: no positive weights")
        return None

    return TileRecord(
        path=path,
        band=band,
        skycell=skycell,
        shape=data.shape,
        data=data_clean,
        weight=weight_clean,
        wcs=wcs_obj,
        digest=_file_digest(path),
    )


def _footprint_sky(wcs_obj, shape: tuple[int, int]) -> SkyCoord | None:
    if wcs_obj is None:
        return None
    h, w = shape
    grid = np.linspace(0, 1, 9)
    ys = grid * (h - 1)
    xs = grid * (w - 1)
    edge_y = np.concatenate([np.zeros_like(xs), np.full_like(xs, h - 1), ys, ys])
    edge_x = np.concatenate([xs, xs, np.zeros_like(ys), np.full_like(ys, w - 1)])
    try:
        if hasattr(wcs_obj, "pixel_to_world"):
            sky = wcs_obj.pixel_to_world(edge_x, edge_y)
            if isinstance(sky, (list, tuple)):
                sky = sky[0]
            return SkyCoord(sky.ra, sky.dec, frame="icrs")
        ra, dec = wcs_obj.pixel_to_world_values(edge_x, edge_y)
        return SkyCoord(ra * u.deg, dec * u.deg, frame="icrs")
    except Exception:
        return None


def build_union_wcs(
    tiles: list[TileRecord],
    pixel_scale_arcsec: float = 0.11,
) -> tuple[WCS, tuple[int, int]] | tuple[None, None]:
    coords = [c for t in tiles if (c := _footprint_sky(t.wcs, t.shape)) is not None]
    if not coords:
        return None, None

    ra_deg = np.concatenate([c.ra.deg for c in coords])
    dec_deg = np.concatenate([c.dec.deg for c in coords])
    if (ra_deg.max() - ra_deg.min()) > 180.0:
        ra_deg = np.where(ra_deg > 180.0, ra_deg - 360.0, ra_deg)

    ra_c = float(np.mean(ra_deg)) % 360.0
    dec_c = float(np.mean(dec_deg))
    scale_deg = pixel_scale_arcsec / 3600.0
    cos_dec = max(np.cos(np.deg2rad(dec_c)), 1e-3)

    out_w = int(np.clip(np.ceil((ra_deg.max() - ra_deg.min()) * cos_dec / scale_deg) + 32, 64, 32000))
    out_h = int(np.clip(np.ceil((dec_deg.max() - dec_deg.min()) / scale_deg) + 32, 64, 32000))

    out_wcs = WCS(naxis=2)
    out_wcs.wcs.crpix = [out_w / 2.0, out_h / 2.0]
    out_wcs.wcs.cdelt = [-scale_deg, scale_deg]
    out_wcs.wcs.crval = [ra_c, dec_c]
    out_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return out_wcs, (out_h, out_w)


def _compute_tile_offset(ref_d: np.ndarray, ref_w: np.ndarray, d: np.ndarray, w: np.ndarray) -> float:
    ov = (ref_w > 0) & (w > 0) & np.isfinite(ref_d) & np.isfinite(d)
    if np.count_nonzero(ov) <= 500:
        return 0.0
    diff = d[ov] - ref_d[ov]
    med = float(np.median(diff))
    mad = float(1.4826 * np.median(np.abs(diff - med)))
    if mad > 0:
        keep = np.abs(diff - med) <= 3.0 * mad
        return float(np.median(diff[keep])) if np.any(keep) else med
    return med


def _reproject_pair(
    tile: TileRecord,
    out_wcs: WCS,
    out_shape: tuple[int, int],
    workers: int,
) -> tuple[np.ndarray, np.ndarray]:
    # reproject_interp supports parallel=workers for multi-core CPU speed without quality loss
    d_proj, _ = reproject_interp(
        (tile.data, tile.wcs),
        out_wcs,
        shape_out=out_shape,
        parallel=workers,
    )
    w_proj, _ = reproject_interp(
        (tile.weight, tile.wcs),
        out_wcs,
        shape_out=out_shape,
        parallel=workers,
    )
    d_proj = np.asarray(d_proj, dtype=np.float32)
    w_proj = np.where(
        np.isfinite(d_proj) & np.isfinite(w_proj) & (w_proj > 0),
        w_proj,
        np.float32(0.0),
    ).astype(np.float32)
    return d_proj, w_proj


def write_master(
    out_path: Path,
    cov_path: Path,
    master: np.ndarray,
    cov: np.ndarray,
    header: fits.Header,
    band: str,
    ntiles: int,
    skycells: list[str],
    mode: str,
    src_root: str,
) -> None:
    joined = ",".join(skycells)
    header["BAND"] = band
    header["NTILES"] = ntiles
    header["NSKYS"] = len(skycells)
    header["SKYCELLS"] = joined[:68]
    header["SRCROOT"] = src_root[:68]
    header["MOSMODE"] = mode
    header["BUNIT"] = "unclipped_float32"
    if len(joined) > 68:
        header.add_history(f"FULL_SKYCELLS={joined}")

    fits.PrimaryHDU(master.astype(np.float32), header=header).writeto(out_path, overwrite=True)
    cov_hdr = header.copy()
    cov_hdr["BAND"] = band
    cov_hdr["NTILES"] = ntiles
    cov_hdr["BUNIT"] = "weight_coverage"
    fits.PrimaryHDU(cov.astype(np.float32), header=cov_hdr).writeto(cov_path, overwrite=True)


def run_ingest(
    root: Path,
    out_dir: Path,
    mode: str = "auto",
    pixel_scale: float = 0.11,
    dedup: bool = True,
    max_workers: int | None = None,
    ram_fraction: float = 0.65,
) -> None:
    workers, ram_budget, ram_info = detect_system_resources(max_workers=max_workers, ram_fraction=ram_fraction)
    print(f"[sys]    workers={workers} | ram_budget={ram_budget / 1024**3:.1f} GB ({ram_info})")
    print(f"[ingest] input_dir = {root.resolve()}")
    print(f"[ingest] out_dir   = {out_dir.resolve()}")
    print(f"[ingest] pixel_scale = {pixel_scale:.4f}\"/px | mode = {mode}")

    files = sorted(p for p in root.rglob("*.asdf") if p.is_file() and not p.name.startswith("."))
    if not files:
        print(f"No .asdf files found under: {root}")
        return

    # Parallel I/O + decompression for ASDF loading
    io_workers = max(1, min(workers, len(files), 8))
    print(f"[ingest] loading {len(files)} file(s) with {io_workers} I/O thread(s)...")
    t_load0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=io_workers) as pool:
        records = list(pool.map(load_tile, files))
    print(f"[ingest] loaded in {time.perf_counter() - t_load0:.1f}s")

    seen_digests: set[str] = set()
    by_band: dict[str, list[TileRecord]] = defaultdict(list)
    for rec in records:
        if rec is None:
            continue
        if dedup and rec.digest in seen_digests:
            print(f"  [SKIP] duplicate {rec.path.name} (digest={rec.digest})")
            continue
        seen_digests.add(rec.digest)
        by_band[rec.band].append(rec)

    out_dir.mkdir(parents=True, exist_ok=True)
    print("[ingest] bands:", {b: len(v) for b, v in sorted(by_band.items())})

    for band, tiles in sorted(by_band.items()):
        skycells = sorted({t.skycell for t in tiles})
        use_mosaic = (mode == "mosaic") or (mode == "auto" and (len(tiles) > 1 or len(skycells) > 1))

        if not use_mosaic and len(tiles) == 1:
            t = tiles[0]
            master = np.where(t.weight > 0, t.data, np.nan).astype(np.float32)
            hdr = (
                t.wcs.to_fits().to_header()
                if (t.wcs is not None and hasattr(t.wcs, "to_fits"))
                else fits.Header()
            )
            write_master(
                out_dir / f"roman_{band}_master.fits",
                out_dir / f"roman_{band}_cov.fits",
                master,
                t.weight,
                hdr,
                band,
                1,
                skycells,
                "SINGLE_FRAME",
                root.name,
            )
            print(f"Wrote {band} [SINGLE_FRAME] shape={master.shape} nan_frac={np.mean(~np.isfinite(master)):.6f}")
            continue

        out_wcs, out_shape = build_union_wcs(tiles, pixel_scale_arcsec=pixel_scale)
        print(f"[mosaic] {band}: tiles={len(tiles)} skycells={skycells} out_shape={out_shape}")

        if out_wcs is not None and out_shape is not None:
            # Memory-aware streaming accumulation: keep only reference tile + accumulators in RAM
            num = np.zeros(out_shape, dtype=np.float64)
            den = np.zeros(out_shape, dtype=np.float64)
            cov = np.zeros(out_shape, dtype=np.float64)
            ref_d: np.ndarray | None = None
            ref_w: np.ndarray | None = None
            failed_wcs = 0
            used_tiles = 0

            for idx, t in enumerate(tiles, start=1):
                if t.wcs is None:
                    failed_wcs += 1
                    print(f"  [WARN] {band}: missing WCS for {t.path.name}")
                    continue
                t0 = time.perf_counter()
                try:
                    print(f"  [{band} {idx}/{len(tiles)}] reprojecting {t.path.name} -> {out_shape} ({workers} threads)")
                    d_proj, w_proj = _reproject_pair(t, out_wcs, out_shape, workers=workers)
                    if ref_d is None:
                        ref_d, ref_w = d_proj, w_proj
                        d_lvl = d_proj
                    else:
                        delta = _compute_tile_offset(ref_d, ref_w, d_proj, w_proj)
                        d_lvl = d_proj - np.float32(delta)

                    ok = w_proj > 0
                    num += np.where(ok, d_lvl.astype(np.float64) * w_proj, 0.0)
                    den += w_proj
                    cov += w_proj
                    used_tiles += 1

                    # Release non-reference tile arrays immediately to keep RAM low
                    if d_proj is not ref_d:
                        del d_proj, w_proj, d_lvl
                    print(f"  [{band} {idx}/{len(tiles)}] done in {time.perf_counter() - t0:.1f}s")
                except Exception as exc:
                    failed_wcs += 1
                    print(f"  [WARN] {band}: reproject failed for {t.path.name}: {exc}")

            del ref_d, ref_w
            gc.collect()

            if used_tiles > 0 and failed_wcs == 0:
                master = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan).astype(np.float32)
                write_master(
                    out_dir / f"roman_{band}_master.fits",
                    out_dir / f"roman_{band}_cov.fits",
                    master,
                    cov,
                    out_wcs.to_header(),
                    band,
                    used_tiles,
                    skycells,
                    "WCS_MOSAIC",
                    root.name,
                )
                print(f"Wrote {band} [WCS_MOSAIC] shape={master.shape} nan_frac={np.mean(~np.isfinite(master)):.6f}")
                del num, den, cov, master
                gc.collect()
                continue

            del num, den, cov
            gc.collect()
            print(
                f"  [WARN] {band}: incomplete WCS reprojection ({failed_wcs}/{len(tiles)} failed); "
                "writing per-skycell masters."
            )

        by_sky: dict[str, list[TileRecord]] = defaultdict(list)
        for t in tiles:
            by_sky[t.skycell].append(t)
        for sky, stiles in sorted(by_sky.items()):
            ref_shape = stiles[0].shape
            num = np.zeros(ref_shape, dtype=np.float64)
            den = np.zeros(ref_shape, dtype=np.float64)
            cov = np.zeros(ref_shape, dtype=np.float64)
            used = 0
            for t in stiles:
                if t.shape != ref_shape:
                    continue
                ok = t.weight > 0
                num += np.where(ok, t.data * t.weight, 0.0)
                den += t.weight
                cov += t.weight
                used += 1
            master = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
            write_master(
                out_dir / f"roman_{band}_{sky}_master.fits",
                out_dir / f"roman_{band}_{sky}_cov.fits",
                master,
                cov,
                fits.Header(),
                band,
                used,
                [sky],
                "PER_SKYCELL_FALLBACK",
                root.name,
            )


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


def resolve_dirs(input_dir: Path | None, out_dir: Path | None, use_gui: bool) -> tuple[Path, Path]:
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


def main() -> None:
    parser = argparse.ArgumentParser(description="General Roman WFI ASDF-to-FITS single-frame & mosaic ingest.")
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("auto", "single", "mosaic"), default="auto")
    parser.add_argument("--pixel-scale", type=float, default=0.11)
    parser.add_argument("--workers", type=int, default=None, help="Max CPU worker threads (default: auto)")
    parser.add_argument("--ram-fraction", type=float, default=0.65, help="Fraction of available RAM to budget")
    parser.add_argument("--no-dedup", action="store_true")
    parser.add_argument("--no-gui", action="store_true")
    args = parser.parse_args()

    input_dir, out_dir = resolve_dirs(args.input_dir, args.out_dir, use_gui=not args.no_gui)
    run_ingest(
        input_dir,
        out_dir,
        mode=args.mode,
        pixel_scale=args.pixel_scale,
        dedup=not args.no_dedup,
        max_workers=args.workers,
        ram_fraction=args.ram_fraction,
    )


if __name__ == "__main__":
    main()
