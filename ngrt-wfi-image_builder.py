from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from astropy.io import fits
import matplotlib.pyplot as plt
from matplotlib.widgets import Button, CheckButtons, RadioButtons, Slider
from scipy.ndimage import distance_transform_edt, gaussian_filter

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

DARK_THEME = {
    "bg": "#0e1116",
    "panel": "#161b22",
    "border": "#2b3340",
    "text": "#e6edf3",
    "muted": "#8b949e",
    "accent": "#58a6ff",
    "btn_hover": "#232b36",
}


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


def heal_and_bg(arr: np.ndarray, max_dist: float = 12.0, halo_sigma: float = 16.0) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float32)
    mask = ~np.isfinite(a)
    if np.any(mask) and np.any(~mask):
        dist, idx = distance_transform_edt(mask, return_indices=True)
        nearest = a[tuple(idx)]
        halo = gaussian_filter(
            np.where(np.isfinite(a), np.maximum(a, 0.0), 0.0),
            sigma=halo_sigma,
        )
        a = np.where(mask & (dist > max_dist), halo, nearest)
    finite = a[np.isfinite(a)]
    bg = np.median(finite) if finite.size else 0.0
    return np.maximum(a - bg, 0.0).astype(np.float32)


def compute_scale(arr: np.ndarray) -> float:
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return 1.0
    med = np.median(finite)
    mad = np.median(np.abs(finite - med))
    return float(max(1.4826 * mad * 4.0, 1e-3))


def wave_rgb(lam: float, width: float, width_desat: float = 0.35) -> np.ndarray:
    t = np.clip((lam - 0.62) / (2.13 - 0.62), 0.0, 1.0)
    rgb = np.array([
        np.exp(-0.5 * ((t - 0.92) / 0.28) ** 2),
        np.exp(-0.5 * ((t - 0.52) / 0.26) ** 2),
        np.exp(-0.5 * ((t - 0.10) / 0.26) ** 2),
    ], dtype=np.float64)
    rgb /= max(rgb.max(), 1e-6)
    bw = np.clip((width - 0.30) / 0.90, 0.0, 1.0) * width_desat
    return (1.0 - bw) * rgb + bw * np.ones(3)


def f146_shelf_rgb(shelf: float) -> np.ndarray:
    s = float(np.clip(shelf, 0.0, 1.0))
    yellow = np.array([1.00, 0.85, 0.12], dtype=np.float64)
    green = np.array([0.18, 1.00, 0.32], dtype=np.float64)
    cyan = np.array([0.10, 0.85, 1.00], dtype=np.float64)
    if s < 0.5:
        u = s / 0.5
        out = (1.0 - u) * yellow + u * green
    else:
        u = (s - 0.5) / 0.5
        out = (1.0 - u) * green + u * cyan
    return out / max(out.max(), 1e-6)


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
        k = max(float(soft), 0.1)
        y = np.arcsinh(x * k) / np.arcsinh(k)
    elif mode == "log":
        k = max(float(soft), 0.1)
        y = np.log1p(x * k) / np.log1p(k)
    elif mode == "mtf":
        m = float(np.clip(midtone, 0.02, 0.98))
        xn = x / (x + 4.0)
        num = (m - 1.0) * xn
        den = (2.0 * m - 1.0) * xn - m
        safe_den = np.where(np.abs(den) < 1e-9, 1e-9, den)
        y = np.clip(num / safe_den, 0.0, 1.5)
    elif mode == "ghs":
        b = max(float(ghs_b), 0.1)
        sp = float(np.clip(soft / 6.0, 0.1, 2.5))
        y = np.log1p(b * x) / np.maximum(np.log1p(b * (x + sp)), 1e-6)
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


def launch_viewer(
    masters_dir: Path,
    out_dir: Path,
    subsample: int = 6,
    width_desat: float = 0.35,
) -> None:
    raw_bands: dict[str, np.ndarray] = {}
    scales: dict[str, float] = {}

    for band in BAND_SPECS:
        path = masters_dir / f"roman_{band}_master.fits"
        if path.exists():
            arr = heal_and_bg(fits.getdata(path))
            raw_bands[band] = arr
            scales[band] = compute_scale(arr)

    present = [b for b in BAND_SPECS if b in raw_bands]
    if not present:
        raise FileNotFoundError(f"No roman_<BAND>_master.fits files found in {masters_dir}")

    preview_bands = {b: raw_bands[b][::subsample, ::subsample] for b in present}
    base_colors = {
        b: wave_rgb(BAND_SPECS[b]["lam"], BAND_SPECS[b]["width"], width_desat=width_desat)
        for b in present
    }

    auto_norm = {"active": True}
    soft_roll = {"active": True}
    locked_denom = {"value": None}

    def compose_raw_rgb(band_dict, params, mode, midtone, ghs_b, f146_luma, shelf, shelf_mix, magenta_mix):
        stretched = {
            b: stretch_band(
                arr,
                scale=scales[b],
                mode=mode,
                lift=params[b][1],
                soft=params[b][2],
                midtone=midtone,
                ghs_b=ghs_b,
            ) * params[b][0]
            for b, arr in band_dict.items()
        }

        h, w = next(iter(stretched.values())).shape
        rgb = np.zeros((h, w, 3), dtype=np.float64)
        color_norm = np.zeros(3, dtype=np.float64)
        luma_acc = np.zeros((h, w), dtype=np.float64)
        luma_w = 0.0

        shelf_col = f146_shelf_rgb(shelf)
        magenta_vec = np.array([1.0, 0.0, 1.0], dtype=np.float64)
        for b, img in stretched.items():
            g = max(params[b][0], 0.0)
            c = base_colors[b].copy()
            if b == "F146":
                c = (1.0 - shelf_mix) * c + shelf_mix * shelf_col
            elif magenta_mix > 0.0 and BAND_SPECS[b]["lam"] in (0.62, 2.13):
                c = (1.0 - magenta_mix) * c + magenta_mix * magenta_vec
            c *= g
            rgb += img[..., None] * c[None, None, :]
            color_norm += c
            if BAND_SPECS[b]["role"] == "tinted_luma":
                luma_acc += img
                luma_w += max(g, 1e-6)

        rgb /= np.maximum(color_norm[None, None, :], 1e-6)
        if luma_w > 0.0 and f146_luma > 0.0:
            luma = luma_acc / luma_w
            rgb = (1.0 - f146_luma) * rgb + f146_luma * luma[..., None]
        return rgb

    def compute_denom(rgb, norm_pct):
        luma = rgb.max(axis=-1)
        active = luma > 1e-4
        ref = luma[active] if np.any(active) else luma.ravel()
        return max(float(np.percentile(ref, norm_pct)), 1e-6)

    def finalize_frame(band_dict, params, mode, midtone, ghs_b, f146_luma, shelf, shelf_mix, magenta_mix, norm_pct, ev):
        rgb = compose_raw_rgb(band_dict, params, mode, midtone, ghs_b, f146_luma, shelf, shelf_mix, magenta_mix)
        if auto_norm["active"] or locked_denom["value"] is None:
            locked_denom["value"] = compute_denom(rgb, norm_pct)
        scaled = (rgb / locked_denom["value"]) * (2.0 ** ev)
        if soft_roll["active"]:
            rolled = np.arcsinh(scaled * 1.5) / np.arcsinh(1.5)
            return np.clip(rolled, 0.0, 2.0).astype(np.float32)
        return np.clip(scaled, 0.0, 2.0).astype(np.float32)

    fig = plt.figure(figsize=(15.5, 9.2))
    ax = fig.add_axes([0.02, 0.06, 0.58, 0.90])

    init_params = {
        b: (BAND_SPECS[b]["gain"], BAND_SPECS[b]["lift"], BAND_SPECS[b]["soft"])
        for b in present
    }
    frame0 = finalize_frame(
        preview_bands, init_params, "linear", 0.25, 1.5, 0.25, 0.5, 0.65, 0.0, 99.95, 0.0
    )
    artist = ax.imshow(np.clip(frame0, 0.0, 1.0), aspect="equal")
    ax.axis("off")

    ctrl_x = 0.63
    rax = fig.add_axes([ctrl_x, 0.80, 0.14, 0.16])
    radio_mode = RadioButtons(rax, STRETCH_MODES, active=0)

    chk_ax = fig.add_axes([ctrl_x + 0.16, 0.84, 0.18, 0.12])
    checks = CheckButtons(chk_ax, ["Auto Norm", "Soft Roll"], [True, True])
    mode_badge = fig.text(ctrl_x + 0.16, 0.805, "mode: linear + roll", color=DARK_THEME["accent"], fontsize=9)

    sliders = {}
    row_h = 0.026
    gap = 0.008
    top_y = 0.74
    for i, b in enumerate(present):
        y = top_y - i * (row_h + gap)
        spec = BAND_SPECS[b]
        sg = Slider(fig.add_axes([ctrl_x + 0.06, y, 0.09, row_h]), f"{b}", 0.0, 2.5, valinit=spec["gain"], valfmt="%.3f")
        sl = Slider(fig.add_axes([ctrl_x + 0.19, y, 0.07, row_h]), "lift", -1.0, 3.0, valinit=spec["lift"], valfmt="%.3f")
        ss = Slider(fig.add_axes([ctrl_x + 0.29, y, 0.065, row_h]), "crv", 0.2, 12.0, valinit=spec["soft"], valfmt="%.3f")
        sliders[b] = (sg, sl, ss)

    base_y = 0.26
    s_shelf = Slider(fig.add_axes([ctrl_x + 0.09, base_y, 0.26, row_h]), "F146 shelf", 0.0, 1.0, valinit=0.5)
    s_smix = Slider(fig.add_axes([ctrl_x + 0.09, base_y - 0.036, 0.12, row_h]), "shelf mix", 0.0, 1.0, valinit=0.65)
    s_mag = Slider(fig.add_axes([ctrl_x + 0.25, base_y - 0.036, 0.10, row_h]), "R+B mag", 0.0, 1.0, valinit=0.0)
    s_luma = Slider(fig.add_axes([ctrl_x + 0.09, base_y - 0.072, 0.26, row_h]), "F146 luma", 0.0, 0.8, valinit=0.25)
    s_ev = Slider(fig.add_axes([ctrl_x + 0.09, base_y - 0.108, 0.11, row_h]), "EV", -3.0, 3.0, valinit=0.0)
    s_norm = Slider(fig.add_axes([ctrl_x + 0.245, base_y - 0.108, 0.105, row_h]), "norm%", 98.0, 99.99, valinit=99.95)
    s_mid = Slider(fig.add_axes([ctrl_x + 0.09, base_y - 0.144, 0.11, row_h]), "MTF mid", 0.02, 0.90, valinit=0.25)
    s_ghs = Slider(fig.add_axes([ctrl_x + 0.245, base_y - 0.144, 0.105, row_h]), "GHS b", 0.1, 8.0, valinit=1.5)

    btn_lock = Button(fig.add_axes([ctrl_x, 0.025, 0.10, 0.042]), "Re-Norm")
    btn_reset = Button(fig.add_axes([ctrl_x + 0.12, 0.025, 0.10, 0.042]), "Reset")
    btn_exp = Button(fig.add_axes([ctrl_x + 0.24, 0.025, 0.11, 0.042]), "Export f32")

    timer = fig.canvas.new_timer(interval=50)
    timer.single_shot = True

    def current_params():
        return {b: tuple(s.val for s in sliders[b]) for b in present}

    def sync_mode_colors(mode: str):
        tags = [f"mode: {mode}"]
        if soft_roll["active"]:
            tags.append("roll")
        mode_badge.set_text(" + ".join(tags))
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
            s_mag.val,
            s_norm.val,
            s_ev.val,
        )
        artist.set_data(np.clip(frame, 0.0, 1.0))
        fig.canvas.draw_idle()

    timer.add_callback(render_now)

    def schedule_update(_=None):
        timer.stop()
        timer.start()

    for sg, sl, ss in sliders.values():
        sg.on_changed(schedule_update)
        sl.on_changed(schedule_update)
        ss.on_changed(schedule_update)
    for sl in (s_shelf, s_smix, s_mag, s_luma, s_ev, s_norm, s_mid, s_ghs):
        sl.on_changed(schedule_update)

    def on_check(label):
        if label == "Auto Norm":
            auto_norm["active"] = not auto_norm["active"]
        elif label == "Soft Roll":
            soft_roll["active"] = not soft_roll["active"]
        schedule_update()

    checks.on_clicked(on_check)
    radio_mode.on_clicked(schedule_update)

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
        s_mag.set_val(0.0)
        s_luma.set_val(0.25)
        s_ev.set_val(0.0)
        s_norm.set_val(99.95)
        s_mid.set_val(0.25)
        s_ghs.set_val(1.5)
        locked_denom["value"] = None
        render_now()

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
            s_mag.val,
        )
        denom = locked_denom["value"] or compute_denom(rgb, s_norm.val)
        scaled = (rgb / denom) * (2.0 ** s_ev.val)
        if soft_roll["active"]:
            full = np.clip(np.arcsinh(scaled * 1.5) / np.arcsinh(1.5), 0.0, 2.0).astype(np.float32)
        else:
            full = np.clip(scaled, 0.0, 2.0).astype(np.float32)

        tif_path = next_available_path(out_dir, f"roman_wfi_{mode}_f32", ".tif")
        meta_path = tif_path.with_suffix(".json")
        try:
            import tifffile
            tifffile.imwrite(tif_path, full)
            meta = {
                "mode": mode,
                "soft_roll": soft_roll["active"],
                "auto_norm": auto_norm["active"],
                "ev": float(s_ev.val),
                "norm_pct": float(s_norm.val),
                "f146_luma": float(s_luma.val),
                "f146_shelf": float(s_shelf.val),
                "shelf_mix": float(s_smix.val),
                "magenta_mix": float(s_mag.val),
                "mtf_mid": float(s_mid.val),
                "ghs_b": float(s_ghs.val),
                "bands": {b: {"gain": params[b][0], "lift": params[b][1], "curve": params[b][2]} for b in present},
            }
            meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(f"Exported: {tif_path} (+ sidecar {meta_path.name})")
        except Exception as e:
            print("tifffile export failed:", e)

    btn_lock.on_clicked(on_renorm)
    btn_reset.on_clicked(on_reset)
    btn_exp.on_clicked(on_export)

    all_sliders = [s_shelf, s_smix, s_mag, s_luma, s_ev, s_norm, s_mid, s_ghs]
    for sg, sl, ss in sliders.values():
        all_sliders.extend([sg, sl, ss])
    apply_dark_theme(
        fig,
        ax,
        {
            "sliders": all_sliders,
            "radios": [radio_mode],
            "checks": [checks],
            "buttons": [btn_lock, btn_reset, btn_exp],
        },
    )
    sync_mode_colors("linear")
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description="Interactive Roman WFI multi-band viewer.")
    parser.add_argument("--masters-dir", type=Path, default=None, help="Directory with roman_<BAND>_master.fits")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for exported TIFFs")
    parser.add_argument("--subsample", type=int, default=6, help="Preview stride for interactive dragging")
    parser.add_argument("--width-desat", type=float, default=0.35, help="Bandwidth desaturation factor")
    parser.add_argument("--no-gui", action="store_true", help="Disable folder picker popups")
    args = parser.parse_args()

    masters_dir, out_dir = resolve_viewer_dirs(args.masters_dir, args.out_dir, use_gui=not args.no_gui)
    launch_viewer(masters_dir, out_dir, args.subsample, args.width_desat)


if __name__ == "__main__":
    main()
