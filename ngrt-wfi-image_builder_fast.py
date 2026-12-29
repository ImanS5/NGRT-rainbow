from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

from astropy.coordinates import SkyCoord
from astropy.io import fits
import astropy.units as u
from astropy.wcs import WCS
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider
import numpy as np
from reproject import reproject_interp
from reproject.mosaicking import find_optimal_celestial_wcs
from scipy.ndimage import distance_transform_edt, gaussian_filter

try:
    import psutil
except ImportError:
    psutil = None

BAND_SPECS = {
    "F062": {"lam": 0.62, "width": 0.27, "gain": 1.00, "lift": 0.00, "soft": 3.0, "role": "rgb"},
    "F087": {"lam": 0.87, "width": 0.22, "gain": 1.00, "lift": 0.00, "soft": 3.0, "role": "rgb"},
    "F106": {"lam": 1.06, "width": 0.27, "gain": 1.00, "lift": 0.00, "soft": 3.0, "role": "rgb"},
    "F129": {"lam": 1.29, "width": 0.26, "gain": 1.00, "lift": 0.00, "soft": 3.0, "role": "rgb"},
    "F146": {"lam": 1.46, "width": 1.15, "gain": 0.35, "lift": 0.15, "soft": 4.5, "role": "tinted_luma"},
    "F158": {"lam": 1.58, "width": 0.34, "gain": 1.00, "lift": 0.00, "soft": 3.0, "role": "rgb"},
    "F184": {"lam": 1.84, "width": 0.34, "gain": 1.00, "lift": 0.00, "soft": 3.0, "role": "rgb"},
    "F213": {"lam": 2.13, "width": 0.31, "gain": 1.00, "lift": 0.00, "soft": 3.0, "role": "rgb"},
}

STRETCH_MODES = ("linear", "asinh", "mtf", "ghs", "log")
COLOR_SPACES = ("srgb", "display_p3", "rec2020")

DARK_THEME = {
    "bg": "#0e1116",
    "panel": "#161b22",
    "border": "#2b3340",
    "text": "#e6edf3",
    "muted": "#8b949e",
    "accent": "#58a6ff",
    "btn_hover": "#232b36",
}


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
        budget_bytes = int(max(512 * 1024**2, vm.available * ram_fraction))
        ram_info = f"{vm.available / 1024**3:.1f}/{vm.total / 1024**3:.1f} GB avail"
    else:
        budget_bytes = int(4 * 1024**3)
        ram_info = "unknown (install psutil for dynamic RAM budgeting)"

    return workers, budget_bytes, ram_info


def recommend_subsample(shape: tuple[int, int], user_subsample: int | None) -> int:
    if user_subsample is not None and user_subsample > 0:
        return int(user_subsample)
    h, w = shape
    peak = max(h, w)
    # Keep interactive preview around ~1400 px on the longest side
    return max(1, int(np.ceil(peak / 1400.0)))


def next_available_path(directory: Path, stem: str, ext: str) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    candidate = directory / f"{stem}{ext}"
    if not candidate.exists():
        return candidate
    idx = 1
    while True:
        candidate = directory / f"{stem}_{idx:02d}{ext}"
        if not candidate.exists():
            return candidate
        idx += 1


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


def resolve_viewer_dirs(
    masters_dir: Path | None,
    out_dir: Path | None,
    use_gui: bool,
) -> tuple[Path, Path]:
    if masters_dir is None and use_gui:
        masters_dir = pick_directory("Select band_masters folder (roman_<BAND>_master.fits)")
    if masters_dir is None:
        raw = input("Enter band_masters directory path: ").strip().strip('"')
        if not raw:
            raise SystemExit("No masters directory selected.")
        masters_dir = Path(raw)

    if out_dir is None and use_gui:
        picked_out = pick_directory(
            "Select export folder for float32 TIFFs (Cancel = <masters_dir>.parent)",
            initial=masters_dir.parent,
        )
        out_dir = picked_out if picked_out is not None else masters_dir.parent
    elif out_dir is None:
        out_dir = masters_dir.parent

    return masters_dir, out_dir


def _extract_celestial_wcs(header: fits.Header) -> WCS | None:
    try:
        wcs = WCS(header, relax=True).celestial
        if wcs.has_celestial:
            return wcs
    except Exception:
        return None
    return None


def _wcs_matches(a: WCS | None, b: WCS | None, shape_a: tuple[int, int], shape_b: tuple[int, int]) -> bool:
    if a is None or b is None or shape_a != shape_b:
        return False
    if not np.allclose(a.wcs.crpix, b.wcs.crpix, atol=1e-3):
        return False
    if not np.allclose(a.wcs.crval, b.wcs.crval, atol=1e-6):
        return False
    mat_a = a.wcs.cd if a.wcs.has_cd() else np.diag(a.wcs.cdelt)
    mat_b = b.wcs.cd if b.wcs.has_cd() else np.diag(b.wcs.cdelt)
    return bool(np.allclose(mat_a, mat_b, rtol=1e-6, atol=1e-10))


def _scale_wcs_to_max_dim(wcs: WCS, shape: tuple[int, int], max_dim: int) -> tuple[WCS, tuple[int, int]]:
    h, w = shape
    peak = max(h, w)
    if max_dim <= 0 or peak <= max_dim:
        return wcs, shape
    factor = peak / float(max_dim)
    out_wcs = wcs.deepcopy()
    if out_wcs.wcs.has_cd():
        out_wcs.wcs.cd = out_wcs.wcs.cd * factor
    else:
        out_wcs.wcs.cdelt = out_wcs.wcs.cdelt * factor
    out_wcs.wcs.crpix = [
        (out_wcs.wcs.crpix[0] - 0.5) / factor + 0.5,
        (out_wcs.wcs.crpix[1] - 0.5) / factor + 0.5,
    ]
    new_h = max(1, int(np.ceil(h / factor)))
    new_w = max(1, int(np.ceil(w / factor)))
    return out_wcs, (new_h, new_w)


def build_bands_union_wcs(
    items: list[tuple[str, np.ndarray, WCS | None]],
    max_union_dim: int = 8192,
) -> tuple[WCS, tuple[int, int]] | tuple[None, None]:
    wcs_inputs = [(arr, wcs) for _, arr, wcs in items if wcs is not None]
    if not wcs_inputs:
        return None, None

    try:
        union_wcs, union_shape = find_optimal_celestial_wcs(wcs_inputs)
        if union_shape[0] > 0 and union_shape[1] > 0:
            return _scale_wcs_to_max_dim(union_wcs, (int(union_shape[0]), int(union_shape[1])), max_union_dim)
    except Exception as exc:
        print(f"[WARN] find_optimal_celestial_wcs failed ({exc}); using bounding-box union.")

    ras, decs, scales = [], [], []
    for _, arr, wcs in items:
        if wcs is None:
            continue
        h, w = arr.shape
        xs = np.linspace(0, w - 1, 5)
        ys = np.linspace(0, h - 1, 5)
        gx, gy = np.meshgrid(xs, ys)
        sky = wcs.pixel_to_world(gx.ravel(), gy.ravel())
        if isinstance(sky, (list, tuple)):
            sky = sky[0]
        sc = SkyCoord(sky.ra, sky.dec, frame="icrs")
        ras.append(sc.ra.deg)
        decs.append(sc.dec.deg)
        px_scale = wcs.proj_plane_pixel_scales()
        scales.append(float(np.mean([s.to(u.deg).value for s in px_scale])))

    if not ras:
        return None, None

    ra_deg = np.concatenate(ras)
    dec_deg = np.concatenate(decs)
    if (ra_deg.max() - ra_deg.min()) > 180.0:
        ra_deg = np.where(ra_deg > 180.0, ra_deg - 360.0, ra_deg)

    ra_c = float(np.mean(ra_deg)) % 360.0
    dec_c = float(np.mean(dec_deg))
    scale_deg = max(float(np.median(scales)), 1e-7)
    cos_dec = max(np.cos(np.deg2rad(dec_c)), 1e-3)

    out_w = max(64, int(np.ceil((ra_deg.max() - ra_deg.min()) * cos_dec / scale_deg)) + 16)
    out_h = max(64, int(np.ceil((dec_deg.max() - dec_deg.min()) / scale_deg)) + 16)

    out_wcs = WCS(naxis=2)
    out_wcs.wcs.crpix = [out_w / 2.0, out_h / 2.0]
    out_wcs.wcs.cdelt = [-scale_deg, scale_deg]
    out_wcs.wcs.crval = [ra_c, dec_c]
    out_wcs.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    return _scale_wcs_to_max_dim(out_wcs, (out_h, out_w), max_union_dim)


def heal_and_bg(arr: np.ndarray, max_dist: float = 12.0, halo_sigma: float = 16.0) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    finite = np.isfinite(a)
    if not np.any(finite):
        return np.zeros_like(a, dtype=np.float32)

    bg = float(np.median(a[finite]))
    if np.all(finite):
        return np.maximum(a - bg, 0.0).astype(np.float32)

    # Bounding-box optimization: run EDT and Gaussian halo only inside the finite footprint + margin
    pad = int(np.ceil(max(max_dist, halo_sigma * 3.0))) + 2
    ys, xs = np.where(finite)
    y0, y1 = max(0, int(ys.min()) - pad), min(a.shape[0], int(ys.max()) + pad + 1)
    x0, x1 = max(0, int(xs.min()) - pad), min(a.shape[1], int(xs.max()) + pad + 1)

    sub = a[y0:y1, x0:x1].copy()
    mask = ~np.isfinite(sub)
    valid_mask = ~mask
    if np.any(mask) and np.any(valid_mask):
        dist, idx = distance_transform_edt(mask, return_indices=True)
        nearest = sub[tuple(idx)]
        halo = gaussian_filter(
            np.where(valid_mask, np.maximum(sub, 0.0), 0.0),
            sigma=halo_sigma,
        )
        sub = np.where(mask & (dist > max_dist), halo, nearest)

    out = np.zeros_like(a, dtype=np.float32)
    out[y0:y1, x0:x1] = np.maximum(sub - bg, 0.0).astype(np.float32)
    return out


def compute_scale(arr: np.ndarray) -> float:
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return 1.0
    med = np.median(finite)
    mad = np.median(np.abs(finite - med))
    p99 = np.percentile(finite, 99.0)
    return float(max(1.4826 * mad * 4.0, p99 * 0.05, 1e-3))


def spectral_band_rgb(
    lam_um: float,
    width_um: float,
    color_space: str = "srgb",
    width_desat: float = 0.35,
) -> np.ndarray:
    t = float(np.clip((lam_um - 0.62) / (2.13 - 0.62), 0.0, 1.0))

    r = np.clip((t - 0.34) / 0.52, 0.0, 1.0) ** 0.85 + 0.16 * np.exp(-0.5 * ((t - 0.0) / 0.16) ** 2)
    g = np.exp(-0.5 * ((t - 0.50) / 0.24) ** 2)
    b = np.exp(-0.5 * ((t - 0.10) / 0.22) ** 2)

    rgb = np.array([r, g, b], dtype=np.float64)
    rgb /= max(float(rgb.max()), 1e-6)

    if color_space == "display_p3":
        rgb *= np.array([1.05, 0.99, 1.02], dtype=np.float64)
    elif color_space == "rec2020":
        rgb *= np.array([1.10, 1.00, 0.95], dtype=np.float64)

    rgb /= max(float(rgb.max()), 1e-6)
    bw = float(np.clip((width_um - 0.30) / 0.90, 0.0, 1.0)) * width_desat
    return (1.0 - bw) * rgb + bw * np.ones(3, dtype=np.float64)


def f146_shelf_rgb(shelf: float, color_space: str = "srgb") -> np.ndarray:
    s = float(np.clip(shelf, 0.0, 1.0))
    yellow = np.array([1.00, 0.85, 0.12], dtype=np.float64)
    green = np.array([0.18, 1.00, 0.32], dtype=np.float64)
    cyan = np.array([0.10, 0.85, 1.00], dtype=np.float64)
    if s < 0.5:
        u_mix = s / 0.5
        out = (1.0 - u_mix) * yellow + u_mix * green
    else:
        u_mix = (s - 0.5) / 0.5
        out = (1.0 - u_mix) * green + u_mix * cyan
    if color_space == "rec2020":
        out = out * np.array([0.92, 1.04, 0.96], dtype=np.float64)
    return out / max(float(out.max()), 1e-6)


def stretch_band(
    arr: np.ndarray,
    scale: float,
    mode: str,
    lift: float,
    soft: float,
    midtone: float,
    ghs_b: float,
) -> np.ndarray:
    s_floor = max(float(scale), 1e-3)
    x = np.maximum(arr / s_floor - lift * 0.60, 0.0)

    if mode == "linear":
        gamma = float(np.clip(3.0 / max(soft, 0.2), 0.30, 3.0))
        y = np.power(x, gamma)
    elif mode == "asinh":
        xn = x / (1.0 + 0.15 * x)
        k = max(float(soft), 0.2)
        y = np.arcsinh(xn * k) / np.arcsinh(k)
    elif mode == "log":
        xn = x / (1.0 + 0.15 * x)
        k = max(float(soft), 0.2)
        y = np.log1p(xn * k) / np.log1p(k)
    elif mode == "mtf":
        m = float(np.clip(midtone, 0.02, 0.98))
        xn = x / (x + 25.0)
        num = (m - 1.0) * xn
        den = (2.0 * m - 1.0) * xn - m
        safe_den = np.where(np.abs(den) < 1e-9, 1e-9, den)
        y = np.clip(num / safe_den, 0.0, 1.5)
    elif mode == "ghs":
        b = max(float(ghs_b), 0.1)
        sp = float(np.clip(soft / 4.0, 0.25, 3.0))
        xn = x / (1.0 + 0.1 * x)
        y = np.log1p(b * xn) / np.maximum(np.log1p(b * (xn + sp)), 1e-6)
    else:
        raise ValueError(f"Unknown stretch mode: {mode}")

    return np.asarray(y, dtype=np.float32)


def apply_dark_theme(fig, ax, controls) -> None:
    t = DARK_THEME
    fig.patch.set_facecolor(t["bg"])
    ax.set_facecolor("#000000")

    for slider in controls["sliders"]:
        sax = slider.ax
        sax.set_facecolor(t["panel"])
        for spine in sax.spines.values():
            spine.set_edgecolor(t["border"])
        slider.poly.set_facecolor(t["accent"])
        slider.track.set_facecolor(t["border"])
        slider.label.set_color(t["text"])
        slider.valtext.set_color(t["muted"])

    for radio in controls["radios"]:
        rax = radio.ax
        rax.set_facecolor(t["panel"])
        for spine in rax.spines.values():
            spine.set_edgecolor(t["border"])
        for lbl in radio.labels:
            lbl.set_color(t["text"])

    for check in controls.get("checks", []):
        cax = check.ax
        cax.set_facecolor(t["panel"])
        for spine in cax.spines.values():
            spine.set_edgecolor(t["border"])
        for lbl in check.labels:
            lbl.set_color(t["text"])

    for button in controls["buttons"]:
        bax = button.ax
        bax.set_facecolor(t["panel"])
        for spine in bax.spines.values():
            spine.set_edgecolor(t["border"])
        button.label.set_color(t["text"])
        button.color = t["panel"]
        button.hovercolor = t["btn_hover"]


def apply_frame_preset(preset: str, valid_mask: np.ndarray, ax, fig) -> None:
    ys, xs = np.where(valid_mask)
    if ys.size == 0 or xs.size == 0:
        return
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)
    h, w = valid_mask.shape

    if preset == "square":
        side = max(y1 - y0 + 1, x1 - x0 + 1)
        hx = hy = 0.5 * side
    elif preset == "horiz_2x1":
        w_box = max(x1 - x0 + 1, 2 * (y1 - y0 + 1))
        hx = 0.5 * w_box
        hy = 0.25 * w_box
    else:  # "fit"
        hx = 0.5 * (x1 - x0 + 1) * 1.03
        hy = 0.5 * (y1 - y0 + 1) * 1.03

    ax.set_xlim(max(0.0, cx - hx), min(float(w), cx + hx))
    ax.set_ylim(min(float(h), cy + hy), max(0.0, cy - hy))
    fig.canvas.draw_idle()


def launch_viewer(
    masters_dir: Path,
    out_dir: Path,
    subsample: int | None = None,
    width_desat: float = 0.35,
    color_space: str = "srgb",
    max_union_dim: int = 8192,
    max_workers: int | None = None,
    ram_fraction: float = 0.65,
) -> None:
    workers, ram_budget, ram_info = detect_system_resources(max_workers=max_workers, ram_fraction=ram_fraction)
    print(f"[sys] workers={workers} | ram_budget={ram_budget / 1024**3:.1f} GB ({ram_info})")

    loaded: list[tuple[str, np.ndarray, WCS | None]] = []
    for band in BAND_SPECS:
        path = masters_dir / f"roman_{band}_master.fits"
        if path.exists():
            with fits.open(path, memmap=False) as hdul:
                hdr = hdul[0].header
                raw_data = np.asarray(hdul[0].data, dtype=np.float32)
            loaded.append((band, raw_data, _extract_celestial_wcs(hdr)))

    if not loaded:
        raise FileNotFoundError(f"No roman_<BAND>_master.fits files found in {masters_dir}")

    union_wcs, union_shape = build_bands_union_wcs(loaded, max_union_dim=max_union_dim)

    raw_bands: dict[str, np.ndarray] = {}
    valid_footprints: list[np.ndarray] = []
    scales: dict[str, float] = {}

    if union_wcs is not None and union_shape is not None:
        print(f"[union] aligning {len(loaded)} band(s) onto union canvas {union_shape} ({workers} threads)")
        ref_shape = union_shape
        for band, raw_data, wcs in loaded:
            if wcs is None:
                print(f"  [WARN] {band}: missing WCS; skipping union reproject.")
                continue
            if _wcs_matches(wcs, union_wcs, raw_data.shape, union_shape):
                print(f"  [{band}] WCS already matches union grid — skipping reproject.")
                proj = raw_data
                fp = np.isfinite(proj) & (proj != 0.0)
            else:
                proj, footprint = reproject_interp(
                    (raw_data, wcs),
                    union_wcs,
                    shape_out=union_shape,
                    parallel=workers,
                )
                proj = np.asarray(proj, dtype=np.float32)
                fp = np.isfinite(proj) & (footprint > 0.0) & (proj != 0.0)
            valid_footprints.append(fp)
            arr = heal_and_bg(proj)
            raw_bands[band] = arr
            scales[band] = compute_scale(arr)
    else:
        ref_shape = loaded[0][1].shape
        for band, raw_data, _ in loaded:
            if raw_data.shape != ref_shape:
                print(f"  [WARN] {band}: no WCS and shape {raw_data.shape} != {ref_shape}; skipping.")
                continue
            valid_footprints.append(np.isfinite(raw_data) & (raw_data != 0.0))
            arr = heal_and_bg(raw_data)
            raw_bands[band] = arr
            scales[band] = compute_scale(arr)

    # Free original loaded arrays immediately to reclaim RAM
    del loaded
    gc.collect()

    present = [b for b in BAND_SPECS if b in raw_bands]
    if not present:
        raise RuntimeError("No bands could be aligned onto a common canvas.")

    combined_valid = (
        np.logical_or.reduce(valid_footprints)
        if valid_footprints
        else np.ones(ref_shape, dtype=bool)
    )
    del valid_footprints

    eff_subsample = recommend_subsample(ref_shape, subsample)
    print(f"[preview] canvas={ref_shape} | subsample={eff_subsample}")
    preview_bands = {b: raw_bands[b][::eff_subsample, ::eff_subsample] for b in present}
    preview_valid = combined_valid[::eff_subsample, ::eff_subsample]
    active_space = {"name": color_space if color_space in COLOR_SPACES else "srgb"}

    def build_colors(space_name: str) -> dict[str, np.ndarray]:
        return {
            b: spectral_band_rgb(
                BAND_SPECS[b]["lam"],
                BAND_SPECS[b]["width"],
                color_space=space_name,
                width_desat=width_desat,
            )
            for b in present
        }

    base_colors = build_colors(active_space["name"])
    auto_norm = {"active": True}
    soft_roll = {"active": True}
    locked_denom = {"value": None}
    last_mode = {"name": "linear"}

    def compose_raw_rgb(band_dict, params, mode, midtone, ghs_b, f146_luma, shelf, shelf_mix):
        h, w = next(iter(band_dict.values())).shape
        rgb = np.zeros((h, w, 3), dtype=np.float32)
        luma_acc = np.zeros((h, w), dtype=np.float32)
        luma_w = 0.0

        shelf_col = f146_shelf_rgb(shelf, active_space["name"]).astype(np.float32)
        for b, arr in band_dict.items():
            g, lift, soft = params[b]
            img = stretch_band(
                arr,
                scale=scales[b],
                mode=mode,
                lift=lift,
                soft=soft,
                midtone=midtone,
                ghs_b=ghs_b,
            ) * np.float32(g)
            c = base_colors[b].astype(np.float32)
            if b == "F146":
                c = (1.0 - np.float32(shelf_mix)) * c + np.float32(shelf_mix) * shelf_col
            rgb += img[..., None] * c[None, None, :]
            if BAND_SPECS[b]["role"] == "tinted_luma":
                luma_acc += img
                luma_w += max(float(g), 1e-6)

        if luma_w > 0.0 and f146_luma > 0.0:
            luma = luma_acc / np.float32(luma_w)
            rgb_luma = np.maximum(rgb.max(axis=-1), np.float32(1e-6))
            target_luma = (1.0 - np.float32(f146_luma)) * rgb_luma + np.float32(f146_luma) * luma
            rgb *= (target_luma / rgb_luma)[..., None]
        return rgb

    def compute_denom(rgb, norm_pct):
        luma = rgb.max(axis=-1)
        active = luma > 1e-4
        ref = luma[active] if np.any(active) else luma.ravel()
        return max(float(np.percentile(ref, norm_pct)), 1e-6)

    def finalize_frame(band_dict, params, mode, midtone, ghs_b, f146_luma, shelf, shelf_mix, norm_pct, ev):
        if mode != last_mode["name"]:
            last_mode["name"] = mode
            locked_denom["value"] = None
        rgb = compose_raw_rgb(band_dict, params, mode, midtone, ghs_b, f146_luma, shelf, shelf_mix)
        if auto_norm["active"] or locked_denom["value"] is None:
            locked_denom["value"] = compute_denom(rgb, norm_pct)
        scaled = (rgb / np.float32(locked_denom["value"])) * np.float32(2.0 ** ev)
        if soft_roll["active"]:
            rolled = np.arcsinh(scaled * np.float32(1.5)) / np.float32(np.arcsinh(1.5))
            return np.clip(rolled, 0.0, 2.0).astype(np.float32)
        return np.clip(scaled, 0.0, 2.0).astype(np.float32)

    fig = plt.figure(figsize=(16.5, 9.4))
    ax = fig.add_axes([0.02, 0.06, 0.55, 0.90])

    init_params = {
        b: (BAND_SPECS[b]["gain"], BAND_SPECS[b]["lift"], BAND_SPECS[b]["soft"])
        for b in present
    }
    frame0 = finalize_frame(
        preview_bands, init_params, "linear", 0.25, 1.5, 0.25, 0.5, 0.65, 99.95, 0.0
    )
    artist = ax.imshow(np.clip(frame0, 0.0, 1.0), aspect="equal")
    ax.axis("off")

    def fit_to_footprint(_event=None):
        mask = preview_valid | (frame0.max(axis=-1) > 1e-4)
        apply_frame_preset("fit", mask, ax, fig)

    fit_to_footprint()

    ctrl_x = 0.595
    rax = fig.add_axes([ctrl_x, 0.80, 0.095, 0.16])
    radio_mode = RadioButtons(rax, STRETCH_MODES, active=0)

    cax_space = fig.add_axes([ctrl_x + 0.105, 0.85, 0.095, 0.11])
    radio_space = RadioButtons(cax_space, COLOR_SPACES, active=COLOR_SPACES.index(active_space["name"]))

    chk_ax = fig.add_axes([ctrl_x + 0.21, 0.85, 0.135, 0.11])
    checks = CheckButtons(chk_ax, ["Auto Norm", "Soft Roll"], [True, True])
    mode_badge = fig.text(
        ctrl_x + 0.105,
        0.785,
        f"mode: linear + roll ({active_space['name']})",
        color=DARK_THEME["accent"],
        fontsize=9,
    )

    sliders = {}
    slider_steps: dict[Slider, float] = {}
    row_h = 0.026
    gap = 0.008
    top_y = 0.74
    for i, b in enumerate(present):
        y = top_y - i * (row_h + gap)
        spec = BAND_SPECS[b]
        sg = Slider(fig.add_axes([ctrl_x + 0.055, y, 0.082, row_h]), f"{b}", 0.0, 2.5, valinit=spec["gain"], valfmt="%.3f")
        sl = Slider(fig.add_axes([ctrl_x + 0.175, y, 0.062, row_h]), "lift", -1.0, 3.0, valinit=spec["lift"], valfmt="%.3f")
        ss = Slider(fig.add_axes([ctrl_x + 0.275, y, 0.062, row_h]), "crv", 0.2, 12.0, valinit=spec["soft"], valfmt="%.3f")
        sliders[b] = (sg, sl, ss)
        slider_steps[sg] = 0.025
        slider_steps[sl] = 0.025
        slider_steps[ss] = 0.05

    base_y = 0.26
    s_shelf = Slider(fig.add_axes([ctrl_x + 0.085, base_y, 0.27, row_h]), "F146 shelf", 0.0, 1.0, valinit=0.5)
    s_smix = Slider(fig.add_axes([ctrl_x + 0.085, base_y - 0.036, 0.27, row_h]), "shelf mix", 0.0, 1.0, valinit=0.65)
    s_luma = Slider(fig.add_axes([ctrl_x + 0.085, base_y - 0.072, 0.27, row_h]), "F146 luma", 0.0, 0.8, valinit=0.25)
    s_ev = Slider(fig.add_axes([ctrl_x + 0.085, base_y - 0.108, 0.11, row_h]), "EV", -3.0, 3.0, valinit=0.0)
    s_norm = Slider(fig.add_axes([ctrl_x + 0.245, base_y - 0.108, 0.11, row_h]), "norm%", 98.0, 99.99, valinit=99.95)
    s_mid = Slider(fig.add_axes([ctrl_x + 0.085, base_y - 0.144, 0.11, row_h]), "MTF mid", 0.02, 0.90, valinit=0.25)
    s_ghs = Slider(fig.add_axes([ctrl_x + 0.245, base_y - 0.144, 0.11, row_h]), "GHS b", 0.1, 8.0, valinit=1.5)

    for sl, step in (
        (s_shelf, 0.02),
        (s_smix, 0.02),
        (s_luma, 0.02),
        (s_ev, 0.05),
        (s_norm, 0.01),
        (s_mid, 0.01),
        (s_ghs, 0.05),
    ):
        slider_steps[sl] = step

    btn_lock = Button(fig.add_axes([ctrl_x, 0.025, 0.082, 0.042]), "Re-Norm")
    btn_fit = Button(fig.add_axes([ctrl_x + 0.09, 0.025, 0.082, 0.042]), "Fit Crop")
    btn_sq = Button(fig.add_axes([ctrl_x + 0.18, 0.025, 0.082, 0.042]), "1:1 Crop")
    btn_2x1 = Button(fig.add_axes([ctrl_x + 0.27, 0.025, 0.082, 0.042]), "2:1 Crop")
    btn_reset = Button(fig.add_axes([ctrl_x, 0.075, 0.12, 0.040]), "Reset")
    btn_exp = Button(fig.add_axes([ctrl_x + 0.135, 0.075, 0.217, 0.040]), "Export f32")

    timer = fig.canvas.new_timer(interval=50)
    timer.single_shot = True

    def current_params():
        return {b: tuple(s.val for s in sliders[b]) for b in present}

    def sync_mode_colors(mode: str):
        tags = [f"mode: {mode}"]
        if soft_roll["active"]:
            tags.append("roll")
        mode_badge.set_text(f"{' + '.join(tags)} ({active_space['name']})")
        for _, _, ss in sliders.values():
            ss.label.set_color(DARK_THEME["text"])
        s_mid.label.set_color(DARK_THEME["accent"] if mode == "mtf" else DARK_THEME["muted"])
        s_ghs.label.set_color(DARK_THEME["accent"] if mode == "ghs" else DARK_THEME["muted"])

    def render_now():
        mode = radio_mode.value_selected
        sync_mode_colors(mode)
        frame = finalize_frame(
            preview_bands,
            current_params(),
            mode,
            s_mid.val,
            s_ghs.val,
            s_luma.val,
            s_shelf.val,
            s_smix.val,
            s_norm.val,
            s_ev.val,
        )
        artist.set_data(np.clip(frame, 0.0, 1.0))
        fig.canvas.draw_idle()

    timer.add_callback(render_now)

    def schedule_update(_=None):
        timer.stop()
        timer.start()

    def on_space_change(label):
        nonlocal base_colors
        active_space["name"] = label
        base_colors = build_colors(label)
        locked_denom["value"] = None
        schedule_update()

    for sg, sl, ss in sliders.values():
        sg.on_changed(schedule_update)
        sl.on_changed(schedule_update)
        ss.on_changed(schedule_update)
    for sl in (s_shelf, s_smix, s_luma, s_ev, s_norm, s_mid, s_ghs):
        sl.on_changed(schedule_update)

    ax_to_slider = {sl.ax: sl for sl in slider_steps}

    def on_scroll(event):
        sl = ax_to_slider.get(event.inaxes)
        if sl is None:
            return
        direction = 1.0 if getattr(event, "step", 0.0) > 0 or event.button == "up" else -1.0
        step = slider_steps[sl] * (0.2 if event.key == "shift" else 1.0)
        new_val = float(np.clip(sl.val + direction * step, sl.valmin, sl.valmax))
        sl.set_val(new_val)

    fig.canvas.mpl_connect("scroll_event", on_scroll)

    def on_check(label):
        if label == "Auto Norm":
            auto_norm["active"] = not auto_norm["active"]
        elif label == "Soft Roll":
            soft_roll["active"] = not soft_roll["active"]
        schedule_update()

    checks.on_clicked(on_check)
    radio_mode.on_clicked(schedule_update)
    radio_space.on_clicked(on_space_change)

    def on_renorm(_event):
        locked_denom["value"] = None
        render_now()

    def on_reset(_event):
        for b in present:
            spec = BAND_SPECS[b]
            sliders[b][0].set_val(spec["gain"])
            sliders[b][1].set_val(spec["lift"])
            sliders[b][2].set_val(spec["soft"])
        s_shelf.set_val(0.5)
        s_smix.set_val(0.65)
        s_luma.set_val(0.25)
        s_ev.set_val(0.0)
        s_norm.set_val(99.95)
        s_mid.set_val(0.25)
        s_ghs.set_val(1.5)
        locked_denom["value"] = None
        render_now()
        fit_to_footprint()

    def on_export(_event):
        mode = radio_mode.value_selected
        params = current_params()
        rgb = compose_raw_rgb(
            raw_bands,
            params,
            mode,
            s_mid.val,
            s_ghs.val,
            s_luma.val,
            s_shelf.val,
            s_smix.val,
        )
        denom = locked_denom["value"] or compute_denom(rgb, s_norm.val)
        scaled = (rgb / np.float32(denom)) * np.float32(2.0 ** s_ev.val)
        if soft_roll["active"]:
            full = np.clip(np.arcsinh(scaled * np.float32(1.5)) / np.float32(np.arcsinh(1.5)), 0.0, 2.0).astype(np.float32)
        else:
            full = np.clip(scaled, 0.0, 2.0).astype(np.float32)

        tif_path = next_available_path(out_dir, f"roman_wfi_{mode}_{active_space['name']}_f32", ".tif")
        meta_path = tif_path.with_suffix(".json")
        try:
            import tifffile
            tifffile.imwrite(tif_path, full)
            meta = {
                "mode": mode,
                "color_space": active_space["name"],
                "soft_roll": soft_roll["active"],
                "auto_norm": auto_norm["active"],
                "denom": float(denom),
                "ev": float(s_ev.val),
                "norm_pct": float(s_norm.val),
                "f146_luma": float(s_luma.val),
                "f146_shelf": float(s_shelf.val),
                "shelf_mix": float(s_smix.val),
                "mtf_mid": float(s_mid.val),
                "ghs_b": float(s_ghs.val),
                "bands": {b: {"gain": params[b][0], "lift": params[b][1], "curve": params[b][2]} for b in present},
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(f"Exported: {tif_path} (+ sidecar {meta_path.name})")
        except Exception as e:
            print("tifffile export failed:", e)
        finally:
            del rgb, scaled, full
            gc.collect()

    btn_lock.on_clicked(on_renorm)
    btn_fit.on_clicked(fit_to_footprint)
    btn_sq.on_clicked(lambda _e: apply_frame_preset("square", preview_valid, ax, fig))
    btn_2x1.on_clicked(lambda _e: apply_frame_preset("horiz_2x1", preview_valid, ax, fig))
    btn_reset.on_clicked(on_reset)
    btn_exp.on_clicked(on_export)

    all_sliders = [s_shelf, s_smix, s_luma, s_ev, s_norm, s_mid, s_ghs]
    for sg, sl, ss in sliders.values():
        all_sliders.extend([sg, sl, ss])
    apply_dark_theme(
        fig,
        ax,
        {
            "sliders": all_sliders,
            "radios": [radio_mode, radio_space],
            "checks": [checks],
            "buttons": [btn_lock, btn_fit, btn_sq, btn_2x1, btn_reset, btn_exp],
        },
    )
    sync_mode_colors("linear")
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Roman WFI multi-band viewer.")
    parser.add_argument("--masters-dir", type=Path, default=None, help="Directory with roman_<BAND>_master.fits")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for exported TIFFs")
    parser.add_argument("--subsample", type=int, default=None, help="Preview stride (default: auto from canvas size)")
    parser.add_argument("--width-desat", type=float, default=0.35, help="Bandwidth desaturation factor")
    parser.add_argument("--color-space", type=str, default="srgb", choices=COLOR_SPACES, help="Output RGB primaries")
    parser.add_argument("--max-union-dim", type=int, default=8192, help="Max width/height for union WCS canvas (0=uncapped)")
    parser.add_argument("--workers", type=int, default=None, help="Max CPU worker threads (default: auto)")
    parser.add_argument("--ram-fraction", type=float, default=0.65, help="Fraction of available RAM to budget")
    parser.add_argument("--no-gui", action="store_true", help="Disable folder picker popups")
    args = parser.parse_args()

    masters_dir, out_dir = resolve_viewer_dirs(args.masters_dir, args.out_dir, use_gui=not args.no_gui)
    launch_viewer(
        masters_dir,
        out_dir,
        args.subsample,
        args.width_desat,
        args.color_space,
        args.max_union_dim,
        args.workers,
        args.ram_fraction,
    )


if __name__ == "__main__":
    main()
