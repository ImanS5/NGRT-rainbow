from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import gc
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import time
import traceback
from urllib.error import URLError
from urllib.request import urlopen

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
_REPROJ_PARAMS = set(inspect.signature(reproject_interp).parameters)
_ORDER_TO_INT = {
    "nearest": 0,
    "bilinear": 1,
    "biquadratic": 2,
    "bicubic": 3,
}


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


def detect_system_resources(
    max_workers: int | None = None,
    ram_fraction: float = 0.65,
) -> tuple[int, int, str]:
    cpu_count = os.cpu_count() or 4
    if max_workers is None or max_workers <= 0:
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


def _classify_product_kind(path: Path) -> str:
    stem = path.stem.lower()
    if stem.endswith("_wcs"):
        return "wcs"
    if stem.endswith("_coadd"):
        return "coadd"
    if stem.endswith("_cal"):
        return "cal"
    return "other"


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


def _layout_cache_path(
    cache_dir: Path,
    product_kind: str,
    skycells: list[str],
    ntiles: int,
    pixel_scale: float,
) -> Path:
    sig = hashlib.sha256(
        f"{product_kind}|{','.join(skycells)}|{ntiles}|{pixel_scale:.6f}".encode()
    ).hexdigest()[:12]
    return cache_dir / f"layout_{product_kind}_{sig}.json"


def _load_cached_layout(
    cache_dir: Path,
    product_kind: str,
    skycells: list[str],
    ntiles: int,
    pixel_scale: float,
    tiles: list[TileRecord],
    tol_deg: float = 0.25,
) -> tuple[WCS, tuple[int, int]] | tuple[None, None]:
    path = _layout_cache_path(cache_dir, product_kind, skycells, ntiles, pixel_scale)
    if not path.exists():
        return None, None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        out_shape = tuple(int(v) for v in payload["out_shape"])
        hdr = fits.Header.fromstring("\n".join(payload["wcs_cards"]), sep="\n")
        wcs_obj = WCS(hdr)

        coords = [c for t in tiles if (c := _footprint_sky(t.wcs, t.shape)) is not None]
        if not coords:
            return None, None
        ra = np.concatenate([c.ra.deg for c in coords])
        dec = np.concatenate([c.dec.deg for c in coords])
        corners_x = np.array([0, out_shape[1] - 1, 0, out_shape[1] - 1], dtype=float)
        corners_y = np.array([0, 0, out_shape[0] - 1, out_shape[0] - 1], dtype=float)
        c_ra, c_dec = wcs_obj.pixel_to_world_values(corners_x, corners_y)
        if (
            ra.min() < c_ra.min() - tol_deg
            or ra.max() > c_ra.max() + tol_deg
            or dec.min() < c_dec.min() - tol_deg
            or dec.max() > c_dec.max() + tol_deg
        ):
            return None, None
        return wcs_obj, out_shape
    except Exception:
        return None, None


def _save_cached_layout(
    cache_dir: Path,
    product_kind: str,
    skycells: list[str],
    ntiles: int,
    pixel_scale: float,
    out_wcs: WCS,
    out_shape: tuple[int, int],
) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = _layout_cache_path(cache_dir, product_kind, skycells, ntiles, pixel_scale)
    hdr_str = out_wcs.to_header().tostring(sep="\n", endcard=False, padding=False)
    payload = {
        "product_kind": product_kind,
        "skycells": skycells,
        "ntiles": ntiles,
        "pixel_scale": pixel_scale,
        "out_shape": [int(out_shape[0]), int(out_shape[1])],
        "wcs_cards": [line for line in hdr_str.splitlines() if line.strip()],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _try_fetch_manifest_hint(manifest_url: str, out_dir: Path) -> None:
    try:
        with urlopen(manifest_url, timeout=5.0) as resp:
            raw = resp.read(256 * 1024)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "manifest_hint.json").write_bytes(raw)
        print(f"[manifest] fetched hint ({len(raw)} bytes)")
    except (URLError, TimeoutError, OSError) as exc:
        print(f"[manifest] offline/skipped ({exc}); continuing with local WCS")


def _tile_bbox_in_union(
    tile: TileRecord,
    out_wcs: WCS,
    out_shape: tuple[int, int],
    pad: int = 8,
) -> tuple[int, int, int, int] | None:
    sky = _footprint_sky(tile.wcs, tile.shape)
    if sky is None:
        return None
    px, py = out_wcs.world_to_pixel(sky)
    px = np.asarray(px, dtype=float)
    py = np.asarray(py, dtype=float)
    ok = np.isfinite(px) & np.isfinite(py)
    if not np.any(ok):
        return None
    x0 = max(0, int(np.floor(px[ok].min())) - pad)
    x1 = min(out_shape[1], int(np.ceil(px[ok].max())) + pad + 1)
    y0 = max(0, int(np.floor(py[ok].min())) - pad)
    y1 = min(out_shape[0], int(np.ceil(py[ok].max())) + pad + 1)
    if x1 <= x0 or y1 <= y0:
        return None
    return y0, y1, x0, x1


def _compute_tile_offset(
    ref_d: np.ndarray | None,
    ref_w: np.ndarray | None,
    d: np.ndarray,
    w: np.ndarray,
) -> float:
    if ref_d is None or ref_w is None:
        return 0.0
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


def _normalize_order(order: str | int) -> int:
    if isinstance(order, int):
        return order
    key = order.strip().lower()
    if key in _ORDER_TO_INT:
        return _ORDER_TO_INT[key]
    raise ValueError(f"Unsupported reproject order: {order!r}")


def _call_reproject(
    array: np.ndarray,
    wcs_in,
    sub_wcs: WCS,
    sub_shape: tuple[int, int],
    workers: int,
    order: str | int,
) -> np.ndarray:
    order_int = _normalize_order(order)
    kwargs: dict[str, object] = {"shape_out": sub_shape, "order": order_int}
    if "parallel" in _REPROJ_PARAMS:
        kwargs["parallel"] = bool(workers > 1)
    if "roundtrip_constraint" in _REPROJ_PARAMS:
        kwargs["roundtrip_constraint"] = False
    proj, _ = reproject_interp((array, wcs_in), sub_wcs, **kwargs)
    return np.asarray(proj, dtype=np.float32)


def _reproject_bbox(
    tile: TileRecord,
    out_wcs: WCS,
    bbox: tuple[int, int, int, int],
    workers: int,
    order: str | int = "bilinear",
) -> tuple[np.ndarray, np.ndarray]:
    y0, y1, x0, x1 = bbox
    sub_wcs = out_wcs.slice((slice(y0, y1), slice(x0, x1)))
    sub_shape = (y1 - y0, x1 - x0)

    d_proj = _call_reproject(tile.data, tile.wcs, sub_wcs, sub_shape, workers=workers, order=order)
    w_min, w_max = float(np.nanmin(tile.weight)), float(np.nanmax(tile.weight))
    if np.isclose(w_min, w_max, rtol=1e-6, atol=1e-9):
        w_proj = np.where(np.isfinite(d_proj), np.float32(w_max), np.float32(0.0))
    else:
        w_proj = _call_reproject(tile.weight, tile.wcs, sub_wcs, sub_shape, workers=workers, order=0)
        w_proj = np.where(np.isfinite(d_proj) & np.isfinite(w_proj) & (w_proj > 0), w_proj, np.float32(0.0))
    return d_proj, w_proj.astype(np.float32)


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
            "(pass --product-kind all or cal to include them)."
        )
        return coadds
    return usable


def run_ingest(
    root: Path,
    out_dir: Path,
    mode: str = "auto",
    product_kind: str = "auto",
    pixel_scale: float = 0.11,
    dedup: bool = True,
    max_workers: int | None = None,
    reproject_workers: int = 1,
    reproject_order: str | int = "bilinear",
    ram_fraction: float = 0.65,
    cache_dir: Path | None = None,
    manifest_url: str | None = None,
) -> None:
    workers, ram_budget, ram_info = detect_system_resources(max_workers=max_workers, ram_fraction=ram_fraction)
    reproj_workers = max(1, int(reproject_workers))
    cache_root = cache_dir if cache_dir is not None else (out_dir / ".layout_cache")
    suffix = "" if product_kind in ("auto", "coadd") else f"_{product_kind}"
    print(
        f"[sys]    io_workers={workers} | reproj_workers={reproj_workers} | "
        f"ram_budget={ram_budget / 1024**3:.1f} GB ({ram_info})"
    )
    print(f"[ingest] input_dir = {root.resolve()}")
    print(f"[ingest] out_dir   = {out_dir.resolve()}")
    print(f"[ingest] pixel_scale = {pixel_scale:.4f}\"/px | mode = {mode} | product = {product_kind}")

    if manifest_url:
        _try_fetch_manifest_hint(manifest_url, out_dir)

    all_files = sorted(p for p in root.rglob("*.asdf") if p.is_file() and not p.name.startswith("."))
    if not all_files:
        print(f"No .asdf files found under: {root}")
        return

    files = _select_product_files(all_files, product_kind=product_kind)
    if not files:
        print(f"No matching .asdf files for product_kind={product_kind}")
        return

    quick_groups: dict[tuple[int, int], list[Path]] = defaultdict(list)
    for p in files:
        st = p.stat()
        quick_groups[(st.st_size, st.st_mtime_ns)].append(p)
    collision_paths = {p for grp in quick_groups.values() if len(grp) > 1 for p in grp}

    io_workers = max(1, min(workers, len(files), 8))
    print(f"[ingest] loading {len(files)} file(s) with {io_workers} I/O thread(s)...")
    t_load0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=io_workers) as pool:
        records = list(
            pool.map(
                lambda p: load_tile(p, compute_digest=(dedup and p in collision_paths)),
                files,
            )
        )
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
        kinds = sorted({t.product_kind for t in tiles})
        kind_tag = kinds[0] if len(kinds) == 1 else "mixed"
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
                out_dir / f"roman_{band}{suffix}_master.fits",
                out_dir / f"roman_{band}{suffix}_cov.fits",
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

        out_wcs, out_shape = _load_cached_layout(
            cache_root, kind_tag, skycells, len(tiles), pixel_scale, tiles
        )
        layout_src = "CACHE"
        if out_wcs is None or out_shape is None:
            out_wcs, out_shape = build_union_wcs(tiles, pixel_scale_arcsec=pixel_scale)
            layout_src = "FRESH"
            if out_wcs is not None and out_shape is not None:
                _save_cached_layout(
                    cache_root, kind_tag, skycells, len(tiles), pixel_scale, out_wcs, out_shape
                )

        print(f"[mosaic] {band}: tiles={len(tiles)} skycells={skycells} out_shape={out_shape} ({layout_src})")

        if out_wcs is not None and out_shape is not None:
            num = np.zeros(out_shape, dtype=np.float64)
            den = np.zeros(out_shape, dtype=np.float64)
            cov = np.zeros(out_shape, dtype=np.float64)
            failed_wcs = 0
            used_tiles = 0

            for idx, t in enumerate(tiles, start=1):
                if t.wcs is None:
                    failed_wcs += 1
                    print(f"  [WARN] {band}: missing WCS for {t.path.name}")
                    continue
                bbox = _tile_bbox_in_union(t, out_wcs, out_shape)
                if bbox is None:
                    failed_wcs += 1
                    print(f"  [WARN] {band}: footprint outside canvas for {t.path.name}")
                    continue
                y0, y1, x0, x1 = bbox
                t0 = time.perf_counter()
                try:
                    print(
                        f"  [{band} {idx}/{len(tiles)}] reprojecting {t.path.name} "
                        f"bbox=({y0}:{y1},{x0}:{x1}) ({reproj_workers} threads)"
                    )
                    d_proj, w_proj = _reproject_bbox(
                        t, out_wcs, bbox, workers=reproj_workers, order=reproject_order
                    )
                    ref_slice = np.where(
                        den[y0:y1, x0:x1] > 0,
                        num[y0:y1, x0:x1] / np.maximum(den[y0:y1, x0:x1], 1e-12),
                        np.nan,
                    )
                    delta = _compute_tile_offset(ref_slice, den[y0:y1, x0:x1], d_proj, w_proj)
                    d_lvl = d_proj - np.float32(delta)

                    ok = w_proj > 0
                    num[y0:y1, x0:x1] += np.where(ok, d_lvl.astype(np.float64) * w_proj, 0.0)
                    den[y0:y1, x0:x1] += w_proj
                    cov[y0:y1, x0:x1] += w_proj
                    used_tiles += 1
                    del d_proj, w_proj, d_lvl, ref_slice
                    print(f"  [{band} {idx}/{len(tiles)}] done in {time.perf_counter() - t0:.1f}s")
                except Exception as exc:
                    failed_wcs += 1
                    print(f"  [WARN] {band}: reproject failed for {t.path.name}: {exc!r}")
                    print(traceback.format_exc())

            if used_tiles > 0 and failed_wcs == 0:
                master = np.where(den > 0, num / np.maximum(den, 1e-12), np.nan).astype(np.float32)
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
                out_dir / f"roman_{band}_{sky}{suffix}_master.fits",
                out_dir / f"roman_{band}_{sky}{suffix}_cov.fits",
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
    parser.add_argument(
        "--product-kind",
        choices=("auto", "coadd", "cal", "all"),
        default="auto",
        help="Filter Roman product suffixes before mosaicking (skips *_wcs.asdf)",
    )
    parser.add_argument("--pixel-scale", type=float, default=0.11)
    parser.add_argument("--workers", type=int, default=None, help="Max I/O worker threads (default: auto)")
    parser.add_argument(
        "--reproject-workers",
        type=int,
        default=1,
        help="Worker threads inside reproject_interp (default: 1 to avoid gwcs contention)",
    )
    parser.add_argument(
        "--reproject-order",
        choices=("nearest", "bilinear", "biquadratic", "bicubic"),
        default="bilinear",
    )
    parser.add_argument("--ram-fraction", type=float, default=0.65, help="Fraction of available RAM to budget")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Offline layout cache directory")
    parser.add_argument("--manifest-url", type=str, default=None, help="Optional online manifest hint URL")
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
        max_workers=args.workers,
        reproject_workers=args.reproject_workers,
        reproject_order=args.reproject_order,
        ram_fraction=args.ram_fraction,
        cache_dir=args.cache_dir,
        manifest_url=args.manifest_url,
    )


if __name__ == "__main__":
    main()