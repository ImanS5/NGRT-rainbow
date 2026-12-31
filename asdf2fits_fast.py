from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import dataclass
import gc
from html.parser import HTMLParser
import json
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
import pandas as pd
from reproject import reproject_interp
import roman_datamodels as rdm

KNOWN_BANDS = {"F062", "F087", "F106", "F129", "F146", "F158", "F184", "F213"}
PROJECT_MANIFEST_NAME = "ngrt_project.json"
RESOLVED_FOOTPRINTS_NAME = "footprints_resolved.csv"


@dataclass
class CanvasPrior:
    wcs: WCS
    shape: tuple[int, int]
    ra_min: float
    ra_max: float
    dec_min: float
    dec_max: float


class _ManifestURIParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.uris: list[str] = []
        self._in_td = False
        self._buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag == "td":
            self._in_td = True
            self._buf = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "td" and self._in_td:
            text = "".join(self._buf).strip()
            if text.startswith("mast:"):
                self.uris.append(text)
            self._in_td = False


def parse_manifest_uris(manifest_path: Path) -> list[str]:
    parser = _ManifestURIParser()
    parser.feed(manifest_path.read_text(encoding="utf-8", errors="replace"))
    return parser.uris


def _classify_uri_or_path(name: str) -> str:
    low = name.lower()
    if low.endswith(("_preview.png", "_thumb.png", ".jpg", ".jpeg", ".png")):
        return "preview"
    if low.endswith("_wcs.asdf"):
        return "wcs"
    if low.endswith("_coadd.asdf"):
        return "coadd"
    if low.endswith("_cal.asdf"):
        return "cal"
    if low.endswith("_asn.json"):
        return "asn"
    return "other"


def _extract_band_from_name(name: str) -> str:
    m = re.search(r"_(f(?:062|087|106|129|146|158|184|213))(?:_|\.|$)", name, re.I)
    return m.group(1).upper() if m else "UNK"


def _extract_skycell_from_name(name: str) -> str:
    stem = Path(name).stem
    for part in stem.split("_"):
        if "m" in part and ("x" in part or "y" in part):
            return part
    return "unknown"


def _skycell_sort_key(path: Path) -> tuple[str, int, int, str]:
    sc = _extract_skycell_from_name(path.name)
    m = re.search(r"x(\d+)y(\d+)", sc)
    xi = int(m.group(1)) if m else 10**9
    yi = int(m.group(2)) if m else 10**9
    region = sc.split("x")[0]
    return (region, yi, xi, path.name)


def discover_sidecars(input_dir: Path | None, manifest_html: Path | None, footprints_csv: Path | None) -> tuple[Path | None, Path | None]:
    search_roots = [p for p in (input_dir, input_dir.parent if input_dir else None, manifest_html.parent if manifest_html else None) if p and p.exists()]
    if manifest_html is None:
        for base in search_roots:
            cands = sorted(base.glob("*manifest*.html")) + sorted(base.glob("*MANIFEST*.htm*"))
            if cands:
                manifest_html = cands[0]
                break
    if footprints_csv is None:
        for base in search_roots:
            cands = sorted(base.glob("*footprint*.csv")) + sorted(base.glob("*Footprint*.csv"))
            if cands:
                footprints_csv = cands[0]
                break
    return manifest_html, footprints_csv


def load_footprints_order(footprints_csv: Path | None) -> dict[str, tuple[float, float, str]]:
    """Return {fileSetName: (dec, ra, s_region)} from MAST Footprints-selection.csv or resolved CSV."""
    if footprints_csv is None or not footprints_csv.exists():
        return {}
    sample = footprints_csv.read_text(encoding="utf-8", errors="replace")[:512]
    sep = ";" if ";" in sample else ","
    df = pd.read_csv(footprints_csv, sep=sep)
    out: dict[str, tuple[float, float, str]] = {}
    for row in df.itertuples(index=False):
        fs = getattr(row, "fileSetName", None) or getattr(row, "tile_stem", None)
        if not fs:
            continue
        ra = float(getattr(row, "ra", 0.0) or 0.0)
        dec = float(getattr(row, "dec", 0.0) or 0.0)
        s_reg = str(getattr(row, "s_region", "") or "")
        out[str(fs)] = (dec, ra, s_reg)
    return out


def fetch_from_mast(
    uris: list[str],
    cache_dir: Path,
    product_kind: str = "auto",
    bands: set[str] | None = None,
    include_previews: bool = False,
    fetch_workers: int = 8,
    skip_existing: bool = True,
) -> list[Path]:
    """Download selected mast:roman_wfi/... URIs into cache_dir using astroquery.mast."""
    has_coadd = any(_classify_uri_or_path(u) == "coadd" for u in uris)
    filtered: list[str] = []
    for uri in uris:
        kind = _classify_uri_or_path(uri)
        if kind == "preview" and not include_previews:
            continue
        if kind == "wcs":
            continue
        if product_kind == "coadd" and kind not in ("coadd", "asn"):
            continue
        if product_kind == "cal" and kind not in ("cal", "asn"):
            continue
        if product_kind == "auto" and has_coadd and kind == "cal":
            continue
        band = _extract_band_from_name(uri)
        if bands and band != "UNK" and band not in bands:
            continue
        filtered.append(uri)

    if not filtered:
        return []

    cache_dir.mkdir(parents=True, exist_ok=True)
    local_targets: dict[str, Path] = {}
    to_download: list[str] = []
    for uri in filtered:
        rel = uri.split("/", 1)[1] if "/" in uri else uri.replace(":", "_")
        dest = cache_dir / rel
        local_targets[uri] = dest
        if skip_existing and dest.exists() and dest.stat().st_size > 0:
            continue
        to_download.append(uri)

    if to_download:
        try:
            from astroquery.mast import Mast
        except ImportError as exc:
            raise RuntimeError("Install astroquery (`pip install astroquery`) to fetch MAST URIs.") from exc

        def _dl_one(uri: str) -> None:
            dest = local_targets[uri]
            dest.parent.mkdir(parents=True, exist_ok=True)
            Mast.download_file(uri, local_path=str(dest))

        t0 = time.perf_counter()
        workers = max(1, min(fetch_workers, len(to_download)))
        print(f"[fetch] downloading {len(to_download)}/{len(filtered)} MAST files ({workers} threads)...")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(_dl_one, to_download))
        print(f"[fetch] completed in {time.perf_counter() - t0:.1f}s")

    return [p for p in local_targets.values() if p.suffix.lower() == ".asdf" and p.exists()]


def _meta_get(meta: object, *keys: str) -> object:
    cur = meta
    for key in keys:
        if cur is None:
            return None
        cur = cur.get(key) if isinstance(cur, dict) else getattr(cur, key, None)
    return cur


def _to_float32_array(obj: object) -> np.ndarray:
    if hasattr(obj, "mask") and hasattr(obj, "data"):
        arr = np.asarray(obj.data, dtype=np.float32)
        mask = np.asarray(obj.mask, dtype=bool)
        if mask.shape == arr.shape:
            arr = np.where(mask, np.nan, arr)
        return arr
    return np.asarray(obj, dtype=np.float32)


def probe_tile_meta(path: Path) -> tuple[Path, str, str]:
    """Fast metadata-only probe (avoids reading full pixel arrays during grouping)."""
    band = _extract_band_from_name(path.name)
    skycell = _extract_skycell_from_name(path.name)
    if band != "UNK" and skycell != "unknown":
        return path, band, skycell
    try:
        with asdf.open(path, memmap=True) as af:
            r = af.tree.get("roman")
            if isinstance(r, dict):
                meta = r.get("meta")
                cand_b = str(_meta_get(meta, "instrument", "optical_element") or "").strip().upper()
                if cand_b in KNOWN_BANDS:
                    band = cand_b
                cand_s = _meta_get(meta, "wcsinfo", "skycell") or _meta_get(meta, "coadd_info", "skycell")
                if cand_s:
                    skycell = str(cand_s)
    except Exception:
        pass
    return path, band, skycell


def load_tile_arrays(path: Path) -> tuple[np.ndarray, np.ndarray, object | None] | None:
    wcs_obj = None
    data = None
    weight = None

    try:
        with rdm.open(path) as model:
            meta = getattr(model, "meta", None)
            wcs_obj = _meta_get(meta, "wcs")
            raw_data = getattr(model, "data", None)
            raw_weight = getattr(model, "weight", None)
            if raw_data is not None:
                data = _to_float32_array(raw_data)
                weight = (
                    _to_float32_array(raw_weight)
                    if raw_weight is not None
                    else np.ones_like(data, dtype=np.float32)
                )
    except Exception:
        pass

    if data is None or wcs_obj is None:
        try:
            with asdf.open(path, memmap=False) as af:
                r = af.tree.get("roman")
                if isinstance(r, dict):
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
        except Exception:
            if data is None:
                return None

    if data is None or weight is None or data.ndim != 2 or weight.shape != data.shape:
        return None

    bad_w = ~np.isfinite(weight) | (weight <= 0.0) | ~np.isfinite(data)
    weight_clean = np.where(bad_w, np.float32(0.0), weight)
    data_clean = np.where(np.isfinite(data), data, np.float32(np.nan))
    if not np.any(weight_clean > 0.0):
        return None
    return data_clean, weight_clean, wcs_obj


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


def _s_region_from_coord(coord: SkyCoord | None) -> str:
    if coord is None or coord.size == 0:
        return ""
    ra = np.asarray(coord.ra.deg, dtype=float)
    dec = np.asarray(coord.dec.deg, dtype=float)
    corners = [
        (ra.min(), dec.min()),
        (ra.max(), dec.min()),
        (ra.max(), dec.max()),
        (ra.min(), dec.max()),
    ]
    pts = " ".join(f"{r:.6f} {d:.6f}" for r, d in corners)
    return f"POLYGON ICRS {pts}"


def build_union_wcs(
    footprints: list[SkyCoord],
    pixel_scale_arcsec: float = 0.11,
    prior: CanvasPrior | None = None,
) -> tuple[CanvasPrior | None, str]:
    if not footprints:
        return None, "NONE"
    ra_deg = np.concatenate([c.ra.deg for c in footprints])
    dec_deg = np.concatenate([c.dec.deg for c in footprints])
    if (ra_deg.max() - ra_deg.min()) > 180.0:
        ra_deg = np.where(ra_deg > 180.0, ra_deg - 360.0, ra_deg)

    ra_min, ra_max = float(ra_deg.min()), float(ra_deg.max())
    dec_min, dec_max = float(dec_deg.min()), float(dec_deg.max())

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
    header["BAND"] = band
    header["NTILES"] = ntiles
    header["NSKYS"] = len(skycells)
    header["SKYCELLS"] = ",".join(skycells)[:68]
    header["SRCROOT"] = src_root[:68]
    header["MOSMODE"] = mode
    header["BUNIT"] = "unclipped_float32"
    fits.PrimaryHDU(master.astype(np.float32), header=header).writeto(out_path, overwrite=True)
    cov_hdr = header.copy()
    cov_hdr["BUNIT"] = "weight_coverage"
    fits.PrimaryHDU(cov.astype(np.float32), header=cov_hdr).writeto(cov_path, overwrite=True)


def write_resolved_footprints_csv(
    out_dir: Path,
    records: list[dict[str, object]],
    source_csv: Path | None,
) -> Path:
    csv_path = out_dir / RESOLVED_FOOTPRINTS_NAME
    df = pd.DataFrame(records)
    df.to_csv(csv_path, sep=";", index=False)
    if source_csv and source_csv.exists():
        (out_dir / "footprints_source.txt").write_text(str(source_csv.resolve()), encoding="utf-8")
    return csv_path


def write_project_manifest(out_dir: Path, payload: dict[str, object]) -> Path:
    manifest_path = out_dir / PROJECT_MANIFEST_NAME
    manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return manifest_path


def _process_band_streaming(
    band: str,
    paths: list[Path],
    out_dir: Path,
    mode: str,
    pixel_scale: float,
    root_name: str,
    suffix: str,
    prior: CanvasPrior | None,
    force: bool = False,
) -> tuple[dict[str, object], CanvasPrior | None]:
    master_path = out_dir / f"roman_{band}{suffix}_master.fits"
    cov_path = out_dir / f"roman_{band}{suffix}_cov.fits"
    skycells = sorted({_extract_skycell_from_name(p.name) for p in paths})

    if not force and master_path.exists() and cov_path.exists():
        try:
            with fits.open(master_path, memmap=True) as hdul:
                hdr = hdul[0].header
                shape = tuple(int(v) for v in hdul[0].data.shape)
            return {
                "band": band,
                "status": "SKIPPED_EXISTING",
                "shape": shape,
                "mosmode": str(hdr.get("MOSMODE", "EXISTING")),
                "ntiles": int(hdr.get("NTILES", len(paths))),
                "skycells": skycells,
                "master_fits": str(master_path.resolve()),
                "cov_fits": str(cov_path.resolve()),
                "footprint_records": [],
                "message": f"Skip {band} [EXISTING] shape={shape}",
            }, prior
        except Exception:
            pass

    use_mosaic = (mode == "mosaic") or (mode == "auto" and (len(paths) > 1 or len(skycells) > 1))

    if not use_mosaic and len(paths) == 1:
        loaded = load_tile_arrays(paths[0])
        if loaded is None:
            return {
                "band": band,
                "status": "FAILED",
                "message": f"{band}: no valid tile",
                "footprint_records": [],
            }, prior
        data, weight, wcs_obj = loaded
        coord = _footprint_sky(wcs_obj, data.shape)
        master = np.where(weight > 0, data, np.nan).astype(np.float32)
        hdr = wcs_obj.to_fits().to_header() if (wcs_obj is not None and hasattr(wcs_obj, "to_fits")) else fits.Header()
        write_master(master_path, cov_path, master, weight, hdr, band, 1, skycells, "SINGLE_FRAME", root_name)
        fp_row = {
            "fileSetName": paths[0].stem,
            "band": band,
            "skycell": _extract_skycell_from_name(paths[0].name),
            "ra": float(coord.ra.deg.mean()) if coord is not None else np.nan,
            "dec": float(coord.dec.deg.mean()) if coord is not None else np.nan,
            "s_region": _s_region_from_coord(coord),
            "source_path": str(paths[0].resolve()),
        }
        return {
            "band": band,
            "status": "OK",
            "shape": list(master.shape),
            "mosmode": "SINGLE_FRAME",
            "ntiles": 1,
            "skycells": skycells,
            "master_fits": str(master_path.resolve()),
            "cov_fits": str(cov_path.resolve()),
            "footprint_records": [fp_row],
            "message": f"Wrote {band} [SINGLE_FRAME] shape={master.shape}",
        }, prior

    tile_meta: list[tuple[Path, SkyCoord | None]] = []
    fp_records: list[dict[str, object]] = []
    for p in paths:
        loaded = load_tile_arrays(p)
        if loaded is None:
            continue
        data, _, wcs_obj = loaded
        coord = _footprint_sky(wcs_obj, data.shape)
        tile_meta.append((p, coord))
        fp_records.append({
            "fileSetName": p.stem,
            "band": band,
            "skycell": _extract_skycell_from_name(p.name),
            "ra": float(coord.ra.deg.mean()) if coord is not None else np.nan,
            "dec": float(coord.dec.deg.mean()) if coord is not None else np.nan,
            "s_region": _s_region_from_coord(coord),
            "source_path": str(p.resolve()),
        })
        del loaded

    coords = [c for _, c in tile_meta if c is not None]
    canvas, layout_src = build_union_wcs(coords, pixel_scale_arcsec=pixel_scale, prior=prior)
    if canvas is None:
        return {
            "band": band,
            "status": "FAILED",
            "message": f"{band}: no WCS prior",
            "footprint_records": fp_records,
        }, prior

    out_wcs, out_shape = canvas.wcs, canvas.shape
    out_h, out_w = out_shape
    print(f"[mosaic] {band}: tiles={len(tile_meta)} skycells={skycells} out_shape={out_shape} ({layout_src})")

    num = np.zeros(out_shape, dtype=np.float64)
    den = np.zeros(out_shape, dtype=np.float64)
    cov = np.zeros(out_shape, dtype=np.float64)
    used_tiles = 0
    failed_wcs = 0

    for idx, (p, fp) in enumerate(tile_meta, start=1):
        loaded = load_tile_arrays(p)
        if loaded is None:
            continue
        data, weight, wcs_obj = loaded
        if wcs_obj is None:
            failed_wcs += 1
            continue

        t0 = time.perf_counter()
        if fp is not None:
            px, py = out_wcs.world_to_pixel(fp)
            x0 = max(0, int(np.floor(np.nanmin(px))) - 8)
            x1 = min(out_w, int(np.ceil(np.nanmax(px))) + 8)
            y0 = max(0, int(np.floor(np.nanmin(py))) - 8)
            y1 = min(out_h, int(np.ceil(np.nanmax(py))) + 8)
        else:
            x0, x1, y0, y1 = 0, out_w, 0, out_h

        if x1 <= x0 or y1 <= y0:
            continue

        sub_wcs = out_wcs.slice((slice(y0, y1), slice(x0, x1)))
        sub_shape = (y1 - y0, x1 - x0)

        d_sub = reproject_interp((data, wcs_obj), sub_wcs, shape_out=sub_shape, return_footprint=False)
        pos = weight[weight > 0]
        if pos.size > 0 and np.allclose(pos.min(), pos.max(), rtol=1e-6, atol=1e-9):
            w_sub = np.where(np.isfinite(d_sub), np.float32(pos.max()), 0.0)
        else:
            w_sub = reproject_interp((weight, wcs_obj), sub_wcs, shape_out=sub_shape, return_footprint=False)
            w_sub = np.where(np.isfinite(d_sub) & np.isfinite(w_sub) & (w_sub > 0), w_sub, 0.0)

        if np.any(w_sub > 0):
            num_s = num[y0:y1, x0:x1]
            den_s = den[y0:y1, x0:x1]
            if used_tiles > 0:
                ref_s = np.where(den_s > 0, num_s / np.maximum(den_s, 1e-12), np.nan)
                d_sub = d_sub - _overlap_offset_pair(ref_s, den_s, d_sub, w_sub)
            ok = w_sub > 0
            num[y0:y1, x0:x1] += np.where(ok, d_sub * w_sub, 0.0)
            den[y0:y1, x0:x1] += w_sub
            cov[y0:y1, x0:x1] += w_sub
            used_tiles += 1

        del data, weight, d_sub, w_sub
        print(f"  [{band} {idx}/{len(tile_meta)}] done in {time.perf_counter() - t0:.1f}s")

    if used_tiles > 0 and failed_wcs == 0:
        master = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)
        mosmode = f"WCS_MOSAIC_{layout_src}"
        write_master(master_path, cov_path, master, cov, out_wcs.to_header(), band, used_tiles, skycells, mosmode, root_name)
        info = {
            "band": band,
            "status": "OK",
            "shape": list(master.shape),
            "mosmode": mosmode,
            "ntiles": used_tiles,
            "skycells": skycells,
            "master_fits": str(master_path.resolve()),
            "cov_fits": str(cov_path.resolve()),
            "footprint_records": fp_records,
            "message": f"Wrote {band} [{mosmode}] shape={master.shape}",
        }
        del num, den, cov, master
        gc.collect()
        return info, canvas

    del num, den, cov
    gc.collect()
    return {
        "band": band,
        "status": "INCOMPLETE_WCS",
        "message": f"{band}: incomplete WCS ({failed_wcs}/{len(tile_meta)})",
        "footprint_records": fp_records,
    }, prior


def _process_band_worker(args: tuple) -> dict[str, object]:
    info, _ = _process_band_streaming(*args)
    return info


def run_ingest(
    root: Path | None,
    out_dir: Path,
    manifest_html: Path | None = None,
    footprints_csv: Path | None = None,
    cache_dir: Path | None = None,
    mode: str = "auto",
    product_kind: str = "auto",
    bands: set[str] | None = None,
    pixel_scale: float = 0.11,
    include_previews: bool = False,
    fetch_workers: int = 8,
    io_workers: int = 4,
    band_workers: int = 1,
    force: bool = False,
) -> None:
    t_start = time.perf_counter()
    manifest_html, footprints_csv = discover_sidecars(root, manifest_html, footprints_csv)
    files: list[Path] = []
    dl_dir = cache_dir or (out_dir / "_mast_cache")

    if manifest_html is not None:
        uris = parse_manifest_uris(manifest_html)
        files.extend(
            fetch_from_mast(
                uris=uris,
                cache_dir=dl_dir,
                product_kind=product_kind,
                bands=bands,
                include_previews=include_previews,
                fetch_workers=fetch_workers,
            )
        )

    if root is not None and root.exists():
        all_local = sorted(p for p in root.rglob("*.asdf") if p.is_file() and not p.name.startswith("."))
        for p in all_local:
            kind = _classify_uri_or_path(p.name)
            if kind == "wcs":
                continue
            if product_kind == "coadd" and kind != "coadd":
                continue
            if product_kind == "cal" and kind != "cal":
                continue
            b = _extract_band_from_name(p.name)
            if bands and b != "UNK" and b not in bands:
                continue
            files.append(p)

    files = sorted({p.resolve() for p in files})
    if not files:
        print("No matching .asdf files to mosaic.")
        return

    fp_meta = load_footprints_order(footprints_csv)
    workers = max(1, min(io_workers, os.cpu_count() or 4, len(files)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        probed = list(pool.map(probe_tile_meta, files))

    by_band: dict[str, list[Path]] = defaultdict(list)
    for p, band, _ in probed:
        by_band[band].append(p)

    def _tile_order(p: Path) -> tuple:
        stem = p.stem
        for fs_name, (dec, ra, _) in fp_meta.items():
            if stem.startswith(fs_name):
                return (0, dec, ra, p.name)
        return (1, *_skycell_sort_key(p))

    ordered_bands = sorted(by_band.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    for b in by_band:
        by_band[b] = sorted(by_band[b], key=_tile_order)

    out_dir.mkdir(parents=True, exist_ok=True)
    suffix = "" if product_kind in ("auto", "coadd") else f"_{product_kind}"
    root_name = manifest_html.stem if manifest_html else (root.name if root else "mast")

    results: list[dict[str, object]] = []
    n_band_workers = max(1, min(band_workers, os.cpu_count() or 1, len(ordered_bands)))
    if n_band_workers > 1 and len(ordered_bands) > 1:
        tasks = [(b, by_band[b], out_dir, mode, pixel_scale, root_name, suffix, None, force) for b, _ in ordered_bands]
        with ProcessPoolExecutor(max_workers=n_band_workers) as pool:
            for info in pool.map(_process_band_worker, tasks):
                print(info["message"])
                results.append(info)
    else:
        prior: CanvasPrior | None = None
        for b, _ in ordered_bands:
            info, prior = _process_band_streaming(b, by_band[b], out_dir, mode, pixel_scale, root_name, suffix, prior, force=force)
            print(info["message"])
            results.append(info)

    fp_rows: list[dict[str, object]] = []
    band_manifest: dict[str, dict[str, object]] = {}
    for info in results:
        fp_rows.extend(info.get("footprint_records") or [])
        band_manifest[str(info["band"])] = {
            k: v for k, v in info.items() if k not in ("footprint_records", "message")
        }

    resolved_fp_csv = write_resolved_footprints_csv(out_dir, fp_rows, footprints_csv)
    project_manifest = write_project_manifest(
        out_dir,
        {
            "version": 1,
            "root_dir": str(root.resolve()) if root else None,
            "out_dir": str(out_dir.resolve()),
            "manifest_html": str(manifest_html.resolve()) if manifest_html else None,
            "footprints_csv_input": str(footprints_csv.resolve()) if footprints_csv else None,
            "footprints_csv": str(resolved_fp_csv.resolve()),
            "cache_dir": str(dl_dir.resolve()),
            "pixel_scale_arcsec": pixel_scale,
            "product_kind": product_kind,
            "bands": band_manifest,
        },
    )
    print(f"[manifest] wrote {project_manifest.name} + {resolved_fp_csv.name}")
    print(f"[ingest] finished in {time.perf_counter() - t_start:.1f}s")


def _tk_root():
    import tkinter as tk

    root = tk.Tk()
    root.withdraw()
    try:
        root.attributes("-topmost", True)
    except Exception:
        pass
    return root


def pick_directory(title: str, initial: Path | None = None) -> Path | None:
    try:
        from tkinter import filedialog

        root = _tk_root()
        selected = filedialog.askdirectory(
            title=title,
            initialdir=str(initial) if initial and initial.exists() else None,
        )
        root.destroy()
        return Path(selected) if selected else None
    except Exception:
        return None


def pick_file(title: str, filetypes: list[tuple[str, str]], initial: Path | None = None) -> Path | None:
    try:
        from tkinter import filedialog

        root = _tk_root()
        selected = filedialog.askopenfilename(
            title=title,
            filetypes=filetypes,
            initialdir=str(initial) if initial and initial.exists() else None,
        )
        root.destroy()
        return Path(selected) if selected else None
    except Exception:
        return None


def resolve_inputs(
    input_dir: Path | None,
    out_dir: Path | None,
    manifest_html: Path | None,
    footprints_csv: Path | None,
    use_gui: bool,
) -> tuple[Path | None, Path, Path | None, Path | None]:
    if use_gui:
        if manifest_html is None:
            picked = pick_file(
                "Select MAST MANIFEST.HTML (Cancel to skip MAST download)",
                [("HTML manifest", "*.html *.htm"), ("All files", "*.*")],
                initial=input_dir,
            )
            if picked is not None:
                manifest_html = picked

        if footprints_csv is None:
            picked_csv = pick_file(
                "Select MAST Footprints CSV (Cancel to auto-discover or generate)",
                [("CSV files", "*.csv"), ("All files", "*.*")],
                initial=manifest_html.parent if manifest_html else input_dir,
            )
            if picked_csv is not None:
                footprints_csv = picked_csv

        if input_dir is None:
            picked_in = pick_directory(
                "Select local Roman WFI .asdf folder (Cancel if using MANIFEST.HTML only)",
                initial=manifest_html.parent if manifest_html else None,
            )
            if picked_in is not None:
                input_dir = picked_in

    if manifest_html is None and input_dir is None:
        raw = input("Enter Roman WFI input folder (or MANIFEST.HTML path): ").strip().strip('"')
        if not raw:
            raise SystemExit("No input folder or manifest selected.")
        p = Path(raw)
        if p.is_file():
            manifest_html = p
        else:
            input_dir = p

    default_out = (
        (input_dir / "band_masters")
        if input_dir is not None
        else (manifest_html.parent / "band_masters" if manifest_html is not None else Path("band_masters"))
    )

    if out_dir is None and use_gui:
        picked_out = pick_directory(
            "Select output folder for band masters (Cancel = default)",
            initial=default_out.parent if default_out.parent.exists() else None,
        )
        out_dir = picked_out if picked_out is not None else default_out
    elif out_dir is None:
        out_dir = default_out

    return input_dir, out_dir, manifest_html, footprints_csv


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch MAST Roman WFI files and stream-mosaic into FITS.")
    parser.add_argument("--manifest-html", type=Path, default=None)
    parser.add_argument("--footprints-csv", type=Path, default=None)
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--input-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--mode", choices=("auto", "single", "mosaic"), default="auto")
    parser.add_argument("--product-kind", choices=("auto", "coadd", "cal"), default="auto")
    parser.add_argument("--bands", type=str, default=None, help="Comma-separated bands, e.g. F062,F106,F146,F213")
    parser.add_argument("--pixel-scale", type=float, default=0.33) # default 0.11 arcsec/pixel
    parser.add_argument("--include-previews", action="store_true")
    parser.add_argument("--fetch-workers", type=int, default=8)
    parser.add_argument("--io-workers", type=int, default=4)
    parser.add_argument("--band-workers", type=int, default=1)
    parser.add_argument("--force", action="store_true", help="Rebuild existing band masters")
    parser.add_argument("--no-gui", action="store_true")
    args = parser.parse_args()

    input_dir, out_dir, manifest_html, footprints_csv = resolve_inputs(
        input_dir=args.input_dir,
        out_dir=args.out_dir,
        manifest_html=args.manifest_html,
        footprints_csv=args.footprints_csv,
        use_gui=not args.no_gui,
    )
    bands = {b.strip().upper() for b in args.bands.split(",") if b.strip()} if args.bands else None
    run_ingest(
        root=input_dir,
        out_dir=out_dir,
        manifest_html=manifest_html,
        footprints_csv=footprints_csv,
        cache_dir=args.cache_dir,
        mode=args.mode,
        product_kind=args.product_kind,
        bands=bands,
        pixel_scale=args.pixel_scale,
        include_previews=args.include_previews,
        fetch_workers=args.fetch_workers,
        io_workers=args.io_workers,
        band_workers=args.band_workers,
        force=args.force,
    )


if __name__ == "__main__":
    main()