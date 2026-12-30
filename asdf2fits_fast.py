from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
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

KNOWN_BANDS = {"F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213"}


@dataclass
class TileRecord:
    path: Path
    band: str
    product_kind: str
    skycell: str
    shape: tuple[int, int]
    data: np.ndarray
    weight: np.ndarray
    wcs: object | None
    digest: str


@dataclass
class CanvasPrior:
    wcs: WCS
    shape: tuple[int, int]
    ra_min: float
    ra_max: float
    dec_min: float
    dec_max: float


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


def _classify_product_kind(path: Path) -> str:
    stem = path.stem.lower()
    if stem.endswith("_wcs"):
        return "wcs"
    if stem.endswith("_coadd"):
        return "coadd"
    if stem.endswith("_cal"):
        return "cal"
    return "other"


def _select_product_files(files: list[Path], product_kind: str) -> list[Path]:
    classified = {p: _classify_product_kind(p) for p in files}
    usable = [p for p, k in classified.items() if k != "wcs"]
    if product_kind == "all":
        return usable
    if product_kind != "auto":
        return [p for p in usable if classified[p] == product_kind]
    coadds = [p for p in usable if classified[p] == "coadd"]
    cals = [p for p in usable if classified[p] == "cal"]
    if coadds and cals:
        print(
            f"[ingest] auto product filter: keeping {len(coadds)} coadd, skipping {len(cals)} cal "
            "(use --product-kind cal or all to override)."
        )
        return coadds
    return usable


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


def load_tile(path: Path, compute_digest: bool = True) -> TileRecord | None:
    product_kind = _classify_product_kind(path)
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

    if data is None or weight is None or data.ndim != 2 or weight.shape != data.shape:
        return None

    bad_w = ~np.isfinite(weight) | (weight <= 0.0) | ~np.isfinite(data)
    weight_clean = np.where(bad_w, np.float32(0.0), weight)
    data_clean = np.where(np.isfinite(data), data, np.float32(np.nan))
    if not np.any(weight_clean > 0.0):
        return None

    st = path.stat()
    digest = _file_digest(path) if compute_digest else f"{st.st_size}:{st.st_mtime_ns}"
    return TileRecord(
        path=path,
        band=band,
        product_kind=product_kind,
        skycell=skycell,
        shape=data.shape,
        data=data_clean,
        weight=weight_clean,
        wcs=wcs_obj,
        digest=digest,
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
    prior: CanvasPrior | None = None,
) -> tuple[CanvasPrior | None, str]:
    coords = [c for t in tiles if (c := _footprint_sky(t.wcs, t.shape)) is not None]
    if not coords:
        return None, "NONE"

    ra_deg = np.concatenate([c.ra.deg for c in coords])
    dec_deg = np.concatenate([c.dec.deg for c in coords])
    if (ra_deg.max() - ra_deg.min()) > 180.0:
        ra_deg = np.where(ra_deg > 180.0, ra_deg - 360.0, ra_deg)

    ra_min, ra_max = float(ra_deg.min()), float(ra_deg.max())
    dec_min, dec_max = float(dec_deg.min()), float(dec_deg.max())

    # Reuse prior canvas only if all tiles lie inside it with a small margin; otherwise expand.
    margin = 0.02
    if prior is not None and (
        ra_min >= prior.ra_min - margin
        and ra_max <= prior.ra_max + margin
        and dec_min >= prior.dec_min - margin
        and dec_max <= prior.dec_max + margin
    ):
        return prior, "PRIOR_REUSED"

    ra_c = float(np.mean(ra_deg)) % 360.0
    dec_c = float(np.mean(dec_deg))
    scale_deg = pixel_scale_arcsec / 3600.0
    cos_dec = max(np.cos(np.deg2rad(dec_c)), 1e-3)

    out_w = int(np.clip(np.ceil((ra_max - ra_min) * cos_dec / scale_deg) + 32, 64, 32000))
    out_h = int(np.clip(np.ceil((dec_max - dec_min) / scale_deg) + 32, 64, 32000))

    out_wcs = WCS(naxis=2)
    out_wcs.wcs.crpix = [out_w / 2.0, out_h / 2.0]
    out_wcs.wcs.cdelt = [-scale_deg, scale_deg]
    out_wcs.wcs.crval = [ra_c, dec_c]
    out_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    src = "PRIOR_EXPANDED" if prior is not None else "FRESH"
    return CanvasPrior(out_wcs, (out_h, out_w), ra_min, ra_max, dec_min, dec_max), src


def _overlap_offset_pair(ref_d: np.ndarray, ref_w: np.ndarray, d: np.ndarray, w: np.ndarray) -> float:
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
    fits.PrimaryHDU(master.astype(np.float32), header=header).writeto(out_path, overwrite=True)
    cov_hdr = header.copy()
    cov_hdr["BUNIT"] = "weight_coverage"
    fits.PrimaryHDU(cov.astype(np.float32), header=cov_hdr).writeto(cov_path, overwrite=True)


def _process_band_with_prior(
    band: str,
    paths: list[Path],
    out_dir: Path,
    mode: str,
    pixel_scale: float,
    root_name: str,
    suffix: str,
    prior: CanvasPrior | None,
) -> tuple[str, CanvasPrior | None]:
    tiles = [rec for p in paths if (rec := load_tile(p, compute_digest=False)) is not None]
    if not tiles:
        return f"{band}: no valid tiles", prior

    skycells = sorted({t.skycell for t in tiles})
    use_mosaic = (mode == "mosaic") or (mode == "auto" and (len(tiles) > 1 or len(skycells) > 1))

    if not use_mosaic and len(tiles) == 1:
        t = tiles[0]
        master = np.where(t.weight > 0, t.data, np.nan).astype(np.float32)
        hdr = t.wcs.to_fits().to_header() if (t.wcs is not None and hasattr(t.wcs, "to_fits")) else fits.Header()
        write_master(
            out_dir / f"roman_{band}{suffix}_master.fits",
            out_dir / f"roman_{band}{suffix}_cov.fits",
            master,
            t.weight,
            hdr,
            band,
            1,
            skycells,
            "SINGLE_FRAME",
            root_name,
        )
        return f"Wrote {band} [SINGLE_FRAME] shape={master.shape}", prior

    canvas, layout_src = build_union_wcs(tiles, pixel_scale_arcsec=pixel_scale, prior=prior)
    if canvas is None:
        return f"{band}: no WCS prior", prior
    out_wcs, out_shape = canvas.wcs, canvas.shape
    print(f"[mosaic] {band}: tiles={len(tiles)} skycells={skycells} out_shape={out_shape} ({layout_src})")

    num = np.zeros(out_shape, dtype=np.float64)
    den = np.zeros(out_shape, dtype=np.float64)
    cov = np.zeros(out_shape, dtype=np.float64)
    used_tiles = 0
    failed_wcs = 0

    for idx, t in enumerate(tiles, start=1):
        if t.wcs is None:
            failed_wcs += 1
            continue
        t0 = time.perf_counter()
        d_proj, _ = reproject_interp((t.data, t.wcs), out_wcs, shape_out=out_shape)
        pos = t.weight[t.weight > 0]
        if pos.size > 0 and np.allclose(pos.min(), pos.max(), rtol=1e-6, atol=1e-9):
            w_proj = np.where(np.isfinite(d_proj), np.float32(pos.max()), 0.0)
        else:
            w_proj, _ = reproject_interp((t.weight, t.wcs), out_wcs, shape_out=out_shape)
            w_proj = np.where(np.isfinite(d_proj) & np.isfinite(w_proj) & (w_proj > 0), w_proj, 0.0)

        active = w_proj > 0
        if np.any(active):
            ys, xs = np.nonzero(active)
            y0, y1, x0, x1 = int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1
            d_sub = d_proj[y0:y1, x0:x1]
            w_sub = w_proj[y0:y1, x0:x1]
            num_sub, den_sub = num[y0:y1, x0:x1], den[y0:y1, x0:x1]
            if used_tiles > 0:
                ref_sub = np.where(den_sub > 0, num_sub / np.maximum(den_sub, 1e-12), np.nan)
                d_sub = d_sub - _overlap_offset_pair(ref_sub, den_sub, d_sub, w_sub)
            ok = w_sub > 0
            num[y0:y1, x0:x1] += np.where(ok, d_sub * w_sub, 0.0)
            den[y0:y1, x0:x1] += w_sub
            cov[y0:y1, x0:x1] += w_sub
            used_tiles += 1
        del d_proj, w_proj
        print(f"  [{band} {idx}/{len(tiles)}] done in {time.perf_counter() - t0:.1f}s")

    if used_tiles > 0 and failed_wcs == 0:
        master = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
        write_master(
            out_dir / f"roman_{band}{suffix}_master.fits",
            out_dir / f"roman_{band}{suffix}_cov.fits",
            master,
            cov,
            out_wcs.to_header(),
            band,
            used_tiles,
            skycells,
            f"WCS_MOSAIC_{layout_src}",
            root_name,
        )
        msg = f"Wrote {band} [WCS_MOSAIC_{layout_src}] shape={master.shape}"
        del num, den, cov, master
        gc.collect()
        return msg, canvas

    del num, den, cov
    gc.collect()
    return f"{band}: incomplete WCS ({failed_wcs}/{len(tiles)})", prior


def _process_band_worker(args: tuple) -> str:
    msg, _ = _process_band_with_prior(*args)
    return msg


def run_ingest(
    root: Path,
    out_dir: Path,
    mode: str = "auto",
    product_kind: str = "auto",
    pixel_scale: float = 0.11,
    dedup: bool = True,
    io_workers: int = 4,
    band_workers: int = 1,
) -> None:
    print(f"[ingest] input_dir = {root.resolve()}")
    print(f"[ingest] out_dir   = {out_dir.resolve()}")

    all_files = sorted(p for p in root.rglob("*.asdf") if p.is_file() and not p.name.startswith("."))
    files = _select_product_files(all_files, product_kind=product_kind)
    if not files:
        print(f"No matching .asdf files under: {root}")
        return
    suffix = "" if product_kind in ("auto", "coadd") else f"_{product_kind}"

    quick_groups: dict[tuple[int, int], list[Path]] = defaultdict(list)
    for p in files:
        st = p.stat()
        quick_groups[(st.st_size, st.st_mtime_ns)].append(p)
    collision_paths = {p for grp in quick_groups.values() if len(grp) > 1 for p in grp}

    workers = max(1, min(io_workers, os.cpu_count() or 4, len(files)))
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(lambda p: load_tile(p, compute_digest=(dedup and p in collision_paths)), files))

    seen_digests: set[str] = set()
    by_band_paths: dict[str, list[Path]] = defaultdict(list)
    for rec in records:
        if rec is None or (dedup and rec.digest in seen_digests):
            continue
        seen_digests.add(rec.digest)
        by_band_paths[rec.band].append(rec.path)

    out_dir.mkdir(parents=True, exist_ok=True)
    ordered = sorted(by_band_paths.items(), key=lambda kv: (-len(kv[1]), kv[0]))

    n_band_workers = max(1, min(band_workers, os.cpu_count() or 1, len(ordered)))
    if n_band_workers > 1 and len(ordered) > 1:
        tasks = [(b, ps, out_dir, mode, pixel_scale, root.name, suffix, None) for b, ps in ordered]
        with ProcessPoolExecutor(max_workers=n_band_workers) as pool:
            for msg in pool.map(_process_band_worker, tasks):
                print(msg)
    else:
        prior: CanvasPrior | None = None
        for b, ps in ordered:
            msg, prior = _process_band_with_prior(b, ps, out_dir, mode, pixel_scale, root.name, suffix, prior)
            print(msg)
    print(f"[ingest] finished in {time.perf_counter() - t0:.1f}s")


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
    parser = argparse.ArgumentParser(description="Roman WFI mosaic ingest with band-prior canvas reuse.")
    parser.add_argument("--input-dir", type=Path, required=False, default=None)
    parser.add_argument("--out-dir", type=Path, required=False, default=None)
    parser.add_argument("--mode", choices=("auto", "single", "mosaic"), default="auto")
    parser.add_argument("--product-kind", choices=("auto", "coadd", "cal", "all"), default="auto")
    parser.add_argument("--pixel-scale", type=float, default=0.11)
    parser.add_argument("--io-workers", type=int, default=4)
    parser.add_argument("--band-workers", type=int, default=1)
    parser.add_argument("--no-dedup", action="store_true")
    parser.add_argument("--no-gui", action="store_true")
    args = parser.parse_args()

    input_dir, out_dir = resolve_dirs(args.input_dir, args.out_dir, use_gui=not args.no_gui)
    run_ingest(
        input_dir,
        out_dir,
        mode=args.mode,
        product_kind=args.product_kind,
        pixel_scale=args.pixel_scale,
        dedup=not args.no_dedup,
        io_workers=args.io_workers,
        band_workers=args.band_workers,
    )


if __name__ == "__main__":
    main()