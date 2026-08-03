"""Per-correction QC / diagnostic report.

After a capture is restored, :func:`build_report` writes a self-contained
folder that lets a human check *what the pipeline measured and did*, and cross-
check it against the airframe vibration the camera itself recorded:

    report.html   one page, all figures embedded (portable, e-mailable)
    fig_*.png     the same figures as raw images
    report.json   every scalar statistic (machine-readable QC gate)
    rows.csv      the row-wise table (open in Excel)

Sections
--------
1. Applied correction      the per-row horizontal shift actually warped into the
                           image (per zone + the dense field) and its range.
2. Measured du / trend     the raw edge displacements measured against the
                           global-shutter bands, the slow cross-modal *trend*
                           the detrender removes, and the residual that becomes
                           the correction - each as a distribution.
3. Coverage                where evidence existed (rows, bands, zones), how much
                           was vegetation-masked, and where the block fallback
                           had to fill in.
4. Airframe vibration      the Camera:IMUAngularVelocity gyro record over the
                           readout window: angular rate, integrated angle, and
                           the frequency content, compared with the frequency
                           content of the correction the image analysis produced.
5. Before / after          a strong vertical-edge strip, undistorted vs
                           corrected, beside the shift that straightened it.

Nothing here changes the restoration; it only observes intermediates that
``restore_capture`` already computed (see the ``chain_diag`` accumulator in
:mod:`plumb.pipeline`). The gyro is reported as an *independent physical
witness* - its phase/axis are not calibrated to the image, so it is used for
amplitude and frequency cross-checks only, never to correct.
"""

from __future__ import annotations

import base64
import io
import json
import math
import os

import cv2
import numpy as np

from .constants import (RGB_FOCAL_PX, RGB_H, RGB_W, READOUT_MS, TAU_LINE_US,
                        ZONE_BLEND, ZONE_CENTRES)

# ------------------------------------------------------------------ theme
_BG = "#0d1117"        # oscilloscope black
_PANEL = "#12181f"
_GRID = "#233041"
_FG = "#c9d4e0"
_MUTE = "#7d8da0"
_ACCENT = "#48d1c0"    # teal - the correction
_DU = "#f0a848"        # amber - measured du
_TREND = "#8a6ce0"     # violet - trend
_RESID = "#48d1c0"     # teal - residual
_ZONE = ("#f0a848", "#48d1c0", "#e05c8a", "#8a6ce0")
_AXES = ("#f0a848", "#48d1c0", "#e05c8a")   # gyro x/y/z


def _style(ax):
    ax.set_facecolor(_PANEL)
    ax.tick_params(colors=_MUTE, labelsize=8)
    for s in ax.spines.values():
        s.set_color(_GRID)
    ax.grid(True, color=_GRID, lw=0.5, alpha=0.6)
    ax.title.set_color(_FG)
    ax.xaxis.label.set_color(_MUTE)
    ax.yaxis.label.set_color(_MUTE)


def _fig_b64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=110, facecolor=_BG,
                bbox_inches="tight", pad_inches=0.15)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _num(x, nd=2):
    """JSON-safe rounding (NaN/inf -> None)."""
    x = float(x)
    return round(x, nd) if np.isfinite(x) else None


def _dist(a, nd=3):
    """Summary of a 1-D array: n, range, mean/std, rms, robust p2.5-p97.5."""
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return dict(n=0)
    return dict(n=int(a.size), min=_num(a.min(), nd), max=_num(a.max(), nd),
                ptp=_num(np.ptp(a), nd), mean=_num(a.mean(), nd),
                std=_num(a.std(), nd), rms=_num(np.sqrt(np.mean(a * a)), nd),
                p2_5=_num(np.percentile(a, 2.5), nd),
                p97_5=_num(np.percentile(a, 97.5), nd))


# ------------------------------------------------------------ computation
def _global_signal(corrsig):
    """The correction actually applied at the image centre column, per row."""
    return np.asarray(corrsig[:, RGB_W // 2], float)


def _gps_latlon(rgb_path):
    """(lat, lon, alt_m) from the capture's EXIF GPS, or (None, None, None)."""
    try:
        from PIL import Image
        gps = Image.open(rgb_path).getexif().get_ifd(0x8825)
        if not gps or 2 not in gps or 4 not in gps:
            return None, None, None

        def dms(v, ref):
            d, m, s = (float(x) for x in v)
            val = d + m / 60.0 + s / 3600.0
            return -val if str(ref).upper() in ("S", "W") else val

        lat = dms(gps[2], gps.get(1, "N"))
        lon = dms(gps[4], gps.get(3, "E"))
        alt = float(gps.get(6, 0.0))
        return lat, lon, alt
    except Exception:
        return None, None, None


def _embed_jpeg(img_bgr, max_w, quality):
    """Downscale a BGR image to <=max_w wide and return a base64 JPEG string."""
    h, w = img_bgr.shape[:2]
    if w > max_w:
        img_bgr = cv2.resize(img_bgr, (max_w, int(round(h * max_w / w))),
                             interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img_bgr,
                           [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return base64.b64encode(buf.tobytes()).decode("ascii")


def _save_intermediates(path, debug, g):
    """Persist every intermediate as one compressed .npz. Everything needed to
    reproduce the correction is kept: the per-row / per-zone signals (``sigs``,
    ``row_z``, ``row_du``), the vegetation mask, the pooled edge samples, the
    per-chain du/trend/residual, and the gyro record. The dense ``corrsig``
    field is NOT stored (it is ~64 MB/capture and exactly reconstructable from
    ``sigs`` via the triangular zone blend -
    ``plumb.pipeline.build_correction``); ``rows.csv`` also has the centre-column
    applied shift per row for quick use."""
    cd = debug["chain_diag"] or []

    def cat(key):
        return (np.concatenate([np.asarray(c[key], float) for c in cd])
                if cd else np.zeros(0))

    chain_id = (np.concatenate([np.full(len(c["du_raw"]), i)
                                for i, c in enumerate(cd)]) if cd else np.zeros(0, int))
    chain_band = np.array([c.get("band", "?") for c in cd]) if cd else np.zeros(0, "U3")
    smp = debug["samples"] or {}
    sy = (np.concatenate([np.full(len(b), y) for y, b in smp.items()])
          if smp else np.zeros(0))
    sblk = np.concatenate(list(smp.values())) if smp else np.zeros((0, 4))
    arrs = dict(
        row_du=debug["row_du"], row_z=debug["row_z"],
        sigs=np.asarray(debug["sigs"], np.float32),
        veg=(np.asarray(debug["veg"]) * 255).astype(np.uint8),
        chain_id=chain_id, chain_band=chain_band, chain_y=cat("ys"),
        chain_x=cat("xs"), chain_du_raw=cat("du_raw"), chain_trend=cat("trend"),
        chain_resid=cat("resid"), chain_w=cat("w"),
        sample_y=sy, sample_du=sblk[:, 0], sample_w=sblk[:, 2], sample_x=sblk[:, 3])
    if g is not None:
        arrs.update(imu_t_ms=g["t_ms"], imu_w_deg=g["w_deg"],
                    imu_theta_deg=g["theta_deg"])
    np.savez_compressed(path, **arrs)


def _spectrum(sig, dt_s, fmax=500.0):
    """One-sided amplitude spectrum of a DC-removed, windowed signal."""
    x = np.asarray(sig, float)
    x = x[np.isfinite(x)]
    if x.size < 16:
        return np.array([]), np.array([])
    x = (x - x.mean()) * np.hanning(x.size)
    amp = np.abs(np.fft.rfft(x)) / x.size
    f = np.fft.rfftfreq(x.size, d=dt_s)
    keep = (f > 0) & (f <= fmax)
    return f[keep], amp[keep]


def _dominant(f, amp, lo=15.0):
    """Peak frequency above `lo` Hz (skip slow drift), or None if there is no
    band above `lo` or the spectrum carries no energy (a flat/all-zero signal,
    e.g. a zero-coverage capture, must not publish a confident fake dominant)."""
    if f.size == 0:
        return None
    m = f >= lo
    if not m.any() or float(np.max(amp[m])) <= 1e-9:
        return None
    return _num(f[m][int(np.argmax(amp[m]))], 1)


def _gyro_diag(files):
    """Parse and summarise the recorded airframe vibration, or None.

    Two honesty guards:
      * the spectrum is the power-sum of the three axes, NOT the FFT of the rate
        magnitude |w| - rectifying the magnitude would double every vibration
        frequency (a 227 Hz shake would read as a phantom 454 Hz);
      * the "implied shift" uses the vibration-band angular excursion (slow
        platform drift removed with the same time constant the pipeline uses to
        detrend each edge chain), not the full angular swing - the slow drift is
        bulk camera motion that causes no jello.
    """
    try:
        from scipy.ndimage import gaussian_filter1d

        from .gyro import integrate_gyro, parse_rgb_meta
        meta = parse_rgb_meta(files["RGB"])
    except Exception as e:                       # missing / unparseable blob
        return None, str(e)
    t_us = np.asarray(meta.imu_t_us, float)
    if t_us.size < 8:
        return None, "too few IMU samples"
    t_ms = (t_us - t_us[0]) / 1000.0
    w_deg = np.degrees(np.asarray(meta.imu_w, float))        # (N,3) deg/s
    _, theta = integrate_gyro(meta)
    theta_deg = np.degrees(theta)                            # (N,3) deg
    dt_s = float(np.median(np.diff(t_us))) * 1e-6
    if not (dt_s > 0):                       # stuck/duplicated IMU timestamps
        return None, "degenerate IMU timestamps (dt=0)"

    # power-sum spectrum across axes (avoids the magnitude-rectification harmonic)
    f = np.fft.rfftfreq(t_us.size, d=dt_s)
    keep = (f > 0) & (f <= 500.0)
    win = np.hanning(t_us.size)
    psum = np.zeros(int(keep.sum()))
    for a in range(3):
        xa = (w_deg[:, a] - w_deg[:, a].mean()) * win
        psum += ((np.abs(np.fft.rfft(xa)) / t_us.size)[keep]) ** 2
    spec_f, spec_amp = f[keep], np.sqrt(psum)

    # vibration-band angular excursion: remove slow drift with the SAME effective
    # Gaussian sigma the pipeline uses to detrend each edge chain. chain_detrend
    # uses sigma = trend_cutoff_rows/2.355 = 500/2.355 = 212 rows (the /2.355 is the
    # FWHM->sigma conversion), i.e. 212 * TAU_LINE seconds, here in IMU samples.
    sigma_s = max((500.0 / 2.355 * TAU_LINE_US * 1e-6) / dt_s, 2.0)  # ~10 samples @1kHz
    axis_names = ("wx", "wy", "wz")
    per_axis = {}
    vib_ptp_deg = []
    for a in range(3):
        fa, ampa = _spectrum(w_deg[:, a], dt_s)
        drift = gaussian_filter1d(theta_deg[:, a], sigma_s, mode="nearest")
        vib = theta_deg[:, a] - drift
        vib_ptp_deg.append(float(np.ptp(vib)))
        per_axis[axis_names[a]] = dict(
            rate_rms_dps=_num(np.sqrt(np.mean(w_deg[:, a] ** 2))),
            rate_peak_dps=_num(np.max(np.abs(w_deg[:, a]))),
            angle_full_ptp_deg=_num(np.ptp(theta_deg[:, a]), 4),
            angle_vib_ptp_deg=_num(vib_ptp_deg[a], 4),
            dominant_hz=_dominant(fa, ampa))
    implied_vib_px = RGB_FOCAL_PX * np.radians(max(vib_ptp_deg))
    return dict(
        t_ms=t_ms, w_deg=w_deg, theta_deg=theta_deg, dt_s=dt_s,
        spec_f=spec_f, spec_amp=spec_amp,
        n_samples=int(t_us.size), imu_freq_hz=_num(meta.imu_frequency, 1),
        window_ms=_num(t_ms[-1], 1), dominant_hz=_dominant(spec_f, spec_amp),
        per_axis=per_axis, implied_vib_shift_px=_num(implied_vib_px),
        readout_ms=_num(READOUT_MS, 1)), None


# ------------------------------------------------------------------ figures
def _fig_correction(row_du, row_z, sigs, corrsig):
    import matplotlib.pyplot as plt
    gsig = _global_signal(corrsig)
    rows = np.arange(RGB_H)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 5.2),
                                   gridspec_kw=dict(width_ratios=[1.35, 1]))
    for ax in (axL, axR):
        _style(ax)
    # left: applied per-row shift + sparse measurements
    have = np.isfinite(row_du)
    axL.scatter(rows[have], row_du[have], s=3, c=_DU, alpha=0.35,
                label="measured row median (sparse)")
    for zi in range(4):
        axL.plot(rows, sigs[zi], lw=0.9, color=_ZONE[zi], alpha=0.85,
                 label=f"zone {zi} applied")
    axL.plot(rows, gsig, lw=1.8, color="#ffffff", alpha=0.9,
             label="centre column applied")
    axL.set_xlabel("image row (top -> bottom, readout order)")
    axL.set_ylabel("horizontal shift  du  [px]")
    axL.set_title("Applied correction per row")
    axL.legend(fontsize=7, facecolor=_PANEL, edgecolor=_GRID,
               labelcolor=_FG, loc="upper right")
    # right: dense correction field
    step = 6
    field = corrsig[::step, ::step]
    vmax = max(1.0, np.percentile(np.abs(corrsig), 99.5))
    im = axR.imshow(field, aspect="auto", cmap="RdBu_r",
                    vmin=-vmax, vmax=vmax,
                    extent=[0, RGB_W, RGB_H, 0])
    axR.set_xlabel("image column")
    axR.set_ylabel("image row")
    axR.set_title("Correction field  dx(row, col)  [px]")
    cb = fig.colorbar(im, ax=axR, fraction=0.046, pad=0.03)
    cb.ax.yaxis.set_tick_params(color=_MUTE, labelsize=7)
    cb.outline.set_edgecolor(_GRID)
    plt.setp(cb.ax.get_yticklabels(), color=_MUTE)
    fig.tight_layout()
    return fig


def _fig_distributions(chain_diag):
    import matplotlib.pyplot as plt
    du = np.concatenate([c["du_raw"] for c in chain_diag]) if chain_diag else np.array([])
    tr = np.concatenate([c["trend"] for c in chain_diag]) if chain_diag else np.array([])
    rs = np.concatenate([c["resid"] for c in chain_diag]) if chain_diag else np.array([])
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, data, col, name, sub in zip(
            axs, (du, tr, rs), (_DU, _TREND, _RESID),
            ("Measured du (raw)", "Cross-modal trend", "Residual -> correction"),
            ("edge displacement vs band", "slow bias the detrender removes",
             "what actually drives the warp")):
        _style(ax)
        if data.size:
            lo, hi = np.percentile(data, (0.5, 99.5))
            rng = max(hi - lo, 0.5)
            ax.hist(np.clip(data, lo - 0.05 * rng, hi + 0.05 * rng),
                    bins=60, color=col, alpha=0.85)
            ax.axvline(np.median(data), color="#ffffff", lw=1, ls="--")
        ax.set_title(name, fontsize=10)
        ax.set_xlabel(f"{sub}  [px]")
        ax.set_ylabel("count")
    fig.tight_layout()
    return fig


def _fig_chains(chain_diag, k=3):
    import matplotlib.pyplot as plt
    chains = sorted(chain_diag, key=lambda c: c["ys"][-1] - c["ys"][0],
                    reverse=True)[:k]
    fig, axs = plt.subplots(1, max(1, len(chains)), figsize=(12, 3.6),
                            squeeze=False)
    axs = axs[0]
    for ax, c in zip(axs, chains):
        _style(ax)
        ys = c["ys"]
        ax.plot(ys, c["du_raw"], lw=0.8, color=_DU, label="du (raw)")
        ax.plot(ys, c["trend"], lw=1.6, color=_TREND, label="trend")
        ax.plot(ys, c["resid"], lw=0.9, color=_RESID, label="residual")
        ax.axhline(0, color=_MUTE, lw=0.5)
        span = int(ys[-1] - ys[0])
        ax.set_title(f"{c.get('band','?')}  x~{int(np.median(c['xs']))}  "
                     f"({span} rows)", fontsize=9)
        ax.set_xlabel("image row")
        ax.set_ylabel("du [px]")
        ax.legend(fontsize=7, facecolor=_PANEL, edgecolor=_GRID,
                  labelcolor=_FG)
    for ax in axs[len(chains):]:
        ax.axis("off")
    fig.suptitle("Longest measured edge chains  (detrend, per edge)",
                 color=_FG, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    return fig


def _fig_coverage(samples, row_du, row_z, chain_diag, veg):
    import matplotlib.pyplot as plt
    rows = np.arange(RGB_H)
    per_row = np.zeros(RGB_H)
    for y, blk in samples.items():
        yi = int(y)
        if 0 <= yi < RGB_H:
            per_row[yi] += len(blk)
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 4),
                                   gridspec_kw=dict(width_ratios=[2, 1]))
    _style(axL); _style(axR)
    axL.fill_between(rows, per_row, color=_ACCENT, alpha=0.35, step="mid")
    axL.plot(rows, per_row, lw=0.6, color=_ACCENT)
    have = np.isfinite(row_du)
    axL.plot(rows[have], np.full(have.sum(), -max(1, per_row.max() * 0.04)),
             "|", color=_DU, ms=4, alpha=0.5, label="row has evidence")
    axL.set_xlabel("image row")
    axL.set_ylabel("edge samples in row")
    axL.set_title("Measurement coverage over the frame")
    axL.legend(fontsize=7, facecolor=_PANEL, edgecolor=_GRID, labelcolor=_FG)
    # per-band bar
    bands = {}
    for c in (chain_diag or []):
        bands[c.get("band", "?")] = bands.get(c.get("band", "?"), 0) + len(c["du_raw"])
    if bands:
        names = list(bands)
        axR.bar(names, [bands[b] for b in names],
                color=[_ZONE[i % 4] for i in range(len(names))], alpha=0.85)
    axR.set_title("Chain samples per band")
    axR.set_ylabel("samples")
    fig.tight_layout()
    return fig


def _fig_vibration(g, gsig):
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(12.5, 3.8))
    for ax in axs:
        _style(ax)
    # readout window, centred in the IMU window (phase not calibrated)
    r0 = 0.5 * (g["window_ms"] - g["readout_ms"])
    r1 = r0 + g["readout_ms"]
    # (a) angular rate
    for a, name in enumerate(("wx", "wy", "wz")):
        axs[0].plot(g["t_ms"], g["w_deg"][:, a], lw=0.8, color=_AXES[a],
                    label=name)
    axs[0].axvspan(r0, r1, color=_ACCENT, alpha=0.10)
    axs[0].set_title("Recorded angular rate")
    axs[0].set_xlabel("time [ms]   (shaded = readout, assumed centred)")
    axs[0].set_ylabel("deg / s")
    axs[0].legend(fontsize=7, facecolor=_PANEL, edgecolor=_GRID, labelcolor=_FG)
    # (b) integrated angle
    for a, name in enumerate(("x", "y", "z")):
        axs[1].plot(g["t_ms"], g["theta_deg"][:, a], lw=1.0, color=_AXES[a],
                    label=f"theta {name}")
    axs[1].axvspan(r0, r1, color=_ACCENT, alpha=0.10)
    axs[1].set_title("Integrated angle over exposure")
    axs[1].set_xlabel("time [ms]")
    axs[1].set_ylabel("deg")
    axs[1].legend(fontsize=7, facecolor=_PANEL, edgecolor=_GRID, labelcolor=_FG)
    # (c) frequency content: gyro rate vs applied correction
    dt_row = TAU_LINE_US * 1e-6
    fd, ampd = _spectrum(gsig, dt_row)
    axc = axs[2]
    if g["spec_f"].size:
        s = g["spec_amp"] / max(g["spec_amp"].max(), 1e-9)
        axc.plot(g["spec_f"], s, lw=1.0, color=_TREND, label="gyro rate")
    if fd.size:
        sd = ampd / max(ampd.max(), 1e-9)
        axc.plot(fd, sd, lw=1.2, color=_ACCENT, label="applied correction")
    axc.set_xlim(0, 300)
    axc.set_title("Frequency content (normalised)")
    axc.set_xlabel("Hz   (amplitude only; phase not calibrated)")
    axc.set_ylabel("rel. amplitude")
    axc.legend(fontsize=7, facecolor=_PANEL, edgecolor=_GRID, labelcolor=_FG)
    fig.tight_layout()
    return fig


def _stretch(s):
    lo, hi = np.percentile(s, (2, 98))
    return np.clip((s.astype(np.float32) - lo) / max(hi - lo, 1.0), 0, 1)


def _pick_edge_tile(corr_gray, corrsig, halfw, bandh):
    """Locate the most *demonstrative* region for a before/after crop: the
    column of the strongest sustained vertical edge, then the row band there
    where that edge exists AND the applied shift (at that very column) bends the
    most - a per-row shift is only visible where the correction varies.

    Only the valid image interior is searched - the undistortion leaves black
    borders whose content/void boundary is the strongest gradient in the frame
    but is a frame artifact, not a rolling-shutter-distorted scene edge.
    Returns (col_centre, row_start)."""
    valid = corr_gray > 3.0
    if not valid.any():                                    # near-black frame
        return RGB_W // 2, max(0, (RGB_H - bandh) // 2)
    gx = np.abs(cv2.Sobel(corr_gray, cv2.CV_32F, 1, 0, ksize=3))
    strong = (gx > np.percentile(gx[valid], 99)) & valid   # top-1% interior grad
    # a column is usable only if its whole +-halfw window is inside content
    col_ok = np.convolve((valid.mean(0) > 0.97).astype(float),
                         np.ones(2 * halfw + 1), "same") >= 2 * halfw
    prof = np.where(col_ok, np.convolve(strong.sum(0).astype(float),
                                        np.ones(15) / 15, "same"), 0.0)
    c = int(np.clip(np.argmax(prof), halfw, RGB_W - halfw - 1)) if prof.max() > 0 \
        else RGB_W // 2
    col_shift = np.asarray(corrsig[:, c], float)           # applied shift AT c
    edge_rows = strong[:, c - halfw:c + halfw + 1].sum(1).astype(float)
    row_ok = valid[:, c - halfw:c + halfw + 1].mean(1) > 0.97
    edge_run = np.convolve(edge_rows * row_ok, np.ones(bandh), "same")
    bend = np.array([np.ptp(col_shift[max(0, y - bandh // 2):y + bandh // 2 + 1])
                     for y in range(RGB_H)])                # shift variation
    band_ok = np.convolve(row_ok.astype(float), np.ones(bandh), "same") >= bandh - 2
    score = edge_run * bend * band_ok
    span = slice(bandh // 2, RGB_H - bandh // 2)
    yc = (span.start + int(np.argmax(score[span]))) if score[span].max() > 0 \
        else RGB_H // 2
    return c, int(np.clip(yc - bandh // 2, 0, RGB_H - bandh))


def _fig_before_after(und, corr, corrsig):
    import matplotlib.pyplot as plt
    cg = cv2.cvtColor(corr, cv2.COLOR_BGR2GRAY)
    ug = cv2.cvtColor(und, cv2.COLOR_BGR2GRAY)
    halfw, bandh = 90, 560
    c, r0 = _pick_edge_tile(cg.astype(np.float32), corrsig, halfw, bandh)
    csl, rsl = slice(c - halfw, c + halfw + 1), slice(r0, r0 + bandh)
    strip_u, strip_c = _stretch(ug[rsl, csl]), _stretch(cg[rsl, csl])
    col_shift = np.asarray(corrsig[:, c], float)
    rows = np.arange(r0, r0 + bandh)
    fig, axs = plt.subplots(1, 3, figsize=(10, 6),
                            gridspec_kw=dict(width_ratios=[1, 1, 0.75]))
    for ax in axs:
        _style(ax)
    ext = [c - halfw, c + halfw, r0 + bandh, r0]
    axs[0].imshow(strip_u, cmap="gray", aspect="auto", extent=ext)
    axs[0].set_title("Before (undistorted)", fontsize=9)
    axs[0].set_ylabel("image row")
    axs[1].imshow(strip_c, cmap="gray", aspect="auto", extent=ext)
    axs[1].set_title("After (corrected)", fontsize=9)
    axs[1].set_yticklabels([])
    axs[2].plot(col_shift[rsl], rows, lw=1.6, color=_ACCENT)
    axs[2].axvline(0, color=_MUTE, lw=0.5, ls="--")
    axs[2].set_ylim(r0 + bandh, r0)
    axs[2].set_title(f"Shift applied\nat col {c}", fontsize=9)
    axs[2].set_xlabel("du [px]")
    fig.suptitle(f"Zoom: scene detail near column {c}, rows {r0}-{r0 + bandh}. "
                 f"The correction is a few-px, high-frequency refinement "
                 f"(sub-pixel at full-frame scale), not a bulk de-warp.",
                 color=_FG, fontsize=9.5)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


# --------------------------------------------------------------- statistics
def _collect_stats(debug, g):
    row_du = debug["row_du"]
    row_z = debug["row_z"]
    sigs = debug["sigs"]
    corrsig = debug["corrsig"]
    chain_diag = debug["chain_diag"] or []
    gsig = _global_signal(corrsig)
    have = np.flatnonzero(np.isfinite(row_du))

    du = np.concatenate([c["du_raw"] for c in chain_diag]) if chain_diag else np.array([])
    tr = np.concatenate([c["trend"] for c in chain_diag]) if chain_diag else np.array([])
    rs = np.concatenate([c["resid"] for c in chain_diag]) if chain_diag else np.array([])
    bands = {}
    for c in chain_diag:
        bands[c.get("band", "?")] = bands.get(c.get("band", "?"), 0) + len(c["du_raw"])

    veg = debug["veg"]
    lat, lon, alt = _gps_latlon(debug["files"]["RGB"])
    stats = dict(
        capture=dict(
            flight=os.path.basename(debug["flight_dir"]), number=int(debug["num"]),
            rgb=os.path.basename(debug["files"]["RGB"]),
            width=RGB_W, height=RGB_H,
            line_time_us=_num(TAU_LINE_US, 3), readout_ms=_num(READOUT_MS, 1),
            lat=_num(lat, 7), lon=_num(lon, 7), alt_m=_num(alt, 1)),
        correction=dict(
            applied_center=_dist(gsig),
            peak_to_peak_px=_num(np.ptp(gsig)),
            max_abs_slope_px_per_row=_num(np.max(np.abs(np.diff(gsig)))),
            field_min_px=_num(corrsig.min()), field_max_px=_num(corrsig.max()),
            zone_amp_std_px=[_num(np.std(sigs[zi])) for zi in range(4)],
            zone_ptp_px=[_num(np.ptp(sigs[zi])) for zi in range(4)]),
        measurement=dict(
            n_chains=len(chain_diag), n_samples=int(du.size),
            du_raw=_dist(du), trend=_dist(tr), residual=_dist(rs),
            samples_per_band=bands),
        coverage=dict(
            rows_with_evidence=int(have.size),
            coverage_fraction=_num(have.size / RGB_H, 3),
            row_span=[int(have.min()), int(have.max())] if have.size else None,
            zone_rows=[int(np.isfinite(row_z[zi]).sum()) for zi in range(4)],
            vegetation_fraction=_num(float((veg > 0.45).mean()), 3)),
    )
    if g is not None:
        # frequency-content cross-check on the same Hz axis
        fd, ampd = _spectrum(gsig, TAU_LINE_US * 1e-6)
        stats["vibration"] = dict(
            n_imu_samples=g["n_samples"], imu_frequency_hz=g["imu_freq_hz"],
            window_ms=g["window_ms"], readout_ms=g["readout_ms"],
            gyro_dominant_hz=g["dominant_hz"],
            correction_dominant_hz=_dominant(fd, ampd),
            vibration_implied_ptp_px=g["implied_vib_shift_px"],
            measured_peak_to_peak_px=_num(np.ptp(gsig)),
            per_axis=g["per_axis"],
            note=("gyro axis/phase are NOT calibrated to the image. The full "
                  "angular swing includes slow platform drift that causes no "
                  "jello; only the vibration-band excursion (slow drift removed) "
                  "is comparable to the measured shift, and only in amplitude and "
                  "frequency, never in phase."))
    else:
        stats["vibration"] = None
    return stats


# ----------------------------------------------------------------- assembly
def _table(d, cols):
    rows = "".join(
        "<tr><th>{}</th>{}</tr>".format(
            k, "".join(f"<td>{'' if v is None else v}</td>" for v in vals))
        for k, vals in d)
    head = "".join(f"<th>{c}</th>" for c in cols)
    return f"<table><thead><tr><th></th>{head}</tr></thead><tbody>{rows}</tbody></table>"


def _dist_rows(name, dd):
    return (name, [dd.get("n"), dd.get("min"), dd.get("max"), dd.get("ptp"),
                   dd.get("mean"), dd.get("std"), dd.get("rms")])


_VIEWER_TPL = r"""
<section class="inspector">
  <h2>Interactive before / after <span class="sub">drag to pan &middot; scroll to zoom &middot; synced &middot; no server</span></h2>
  <div class="ba-tools">
    <button id="ba-reset" class="ba-btn">reset view</button>
    <label class="ba-zl">zoom <input id="ba-zoom" type="range" min="1" max="20" step="0.1" value="1"></label>
    <span id="ba-read" class="ba-read">hover the image to read the applied shift</span>
  </div>
  <div class="ba-wrap">
    <div class="ba-pane" id="ba-p0" style="aspect-ratio:__ASPECT__">
      <img id="ba-before" src="data:image/jpeg;base64,__BEFORE__" draggable="false" alt="before">
      <div class="ba-tag">BEFORE (undistorted)</div><div class="ba-guide" id="ba-g0"></div>
    </div>
    <div class="ba-pane" id="ba-p1" style="aspect-ratio:__ASPECT__">
      <img id="ba-after" src="data:image/jpeg;base64,__AFTER__" draggable="false" alt="after">
      <div class="ba-tag">AFTER (corrected)</div><div class="ba-guide" id="ba-g1"></div>
    </div>
  </div>
  <p class="note">Both panes are locked together &mdash; pan or zoom either one and the other
    follows, so the same scene detail can be compared in raw and corrected geometry. The readout
    is the horizontal shift PLUMB applied at the pixel under the cursor.</p>
</section>
<script>
(function(){
  var W=__W__, H=__H__, Z=__ZONES__, ZC=__ZC__, ZB=__ZB__;
  var imgs=[document.getElementById('ba-before'),document.getElementById('ba-after')];
  var panes=[document.getElementById('ba-p0'),document.getElementById('ba-p1')];
  var guides=[document.getElementById('ba-g0'),document.getElementById('ba-g1')];
  var read=document.getElementById('ba-read'), zs=document.getElementById('ba-zoom');
  var s=1, tx=0, ty=0, drag=null;
  function pw(){return panes[0].clientWidth;}
  function ph(){return panes[0].clientHeight;}
  function apply(){
    var mnx=pw()*(1-s), mny=ph()*(1-s);
    tx=Math.min(0,Math.max(mnx,tx)); ty=Math.min(0,Math.max(mny,ty));
    var t='translate('+tx+'px,'+ty+'px) scale('+s+')';
    imgs[0].style.transform=t; imgs[1].style.transform=t; zs.value=s;
  }
  function zoomAt(cx,cy,ns){ ns=Math.max(1,Math.min(20,ns));
    tx=cx-(cx-tx)*ns/s; ty=cy-(cy-ty)*ns/s; s=ns; apply(); }
  function shiftAt(row,col){ var num=0,den=0; row=Math.max(0,Math.min(H-1,row|0));
    for(var zi=0;zi<4;zi++){ var wz=1-Math.abs(col-ZC[zi])/ZB; if(wz<0)wz=0;
      num+=Z[zi][row]*wz; den+=wz; } return den>1e-6?num/den:0; }
  panes.forEach(function(p){
    p.addEventListener('wheel',function(e){ e.preventDefault();
      var r=p.getBoundingClientRect();
      zoomAt(e.clientX-r.left, e.clientY-r.top, s*(e.deltaY<0?1.15:1/1.15)); },{passive:false});
    p.addEventListener('mousedown',function(e){ drag={x:e.clientX,y:e.clientY}; e.preventDefault(); });
    p.addEventListener('mousemove',function(e){
      var r=p.getBoundingClientRect(), cx=e.clientX-r.left, cy=e.clientY-r.top;
      if(drag){ tx+=e.clientX-drag.x; ty+=e.clientY-drag.y; drag={x:e.clientX,y:e.clientY}; apply(); }
      var col=((cx-tx)/s)/pw()*W, row=((cy-ty)/s)/ph()*H;
      guides[0].style.top=guides[1].style.top=cy+'px';
      read.textContent='row '+(row|0)+'  ·  col '+(col|0)+'  ·  applied du '+shiftAt(row,col).toFixed(2)+' px'; });
  });
  window.addEventListener('mouseup',function(){ drag=null; });
  zs.addEventListener('input',function(){ zoomAt(pw()/2,ph()/2, parseFloat(zs.value)); });
  document.getElementById('ba-reset').addEventListener('click',function(){ s=1;tx=0;ty=0;apply(); });
  window.addEventListener('resize', apply); apply();
})();
</script>
"""


def _viewer_section(und, corrected, sigs, viewer_px, quality=80):
    """Self-contained interactive before/after pane (synced pan+zoom, per-pixel
    applied-shift readout). No server, no external assets: the two images are
    embedded JPEGs and the per-zone signals are inlined so JS can reproduce the
    exact per-(row,col) correction under the cursor."""
    zones = json.dumps([[round(float(v), 2) for v in sigs[zi]] for zi in range(4)])
    return (_VIEWER_TPL
            .replace("__BEFORE__", _embed_jpeg(und, viewer_px, quality))
            .replace("__AFTER__", _embed_jpeg(corrected, viewer_px, quality))
            .replace("__ASPECT__", f"{RGB_W} / {RGB_H}")
            .replace("__ZONES__", zones)
            .replace("__ZC__", json.dumps([float(x) for x in ZONE_CENTRES]))
            .replace("__ZB__", str(float(ZONE_BLEND)))
            .replace("__W__", str(RGB_W)).replace("__H__", str(RGB_H)))


def _html(stats, figs, gyro_err, viewer_html=""):
    cap = stats["capture"]
    cor = stats["correction"]
    mea = stats["measurement"]
    cov = stats["coverage"]
    vib = stats["vibration"]

    dist_tbl = _table(
        [_dist_rows("measured du (raw)", mea["du_raw"]),
         _dist_rows("cross-modal trend", mea["trend"]),
         _dist_rows("residual -> correction", mea["residual"]),
         _dist_rows("applied (centre col)", cor["applied_center"])],
        ["n", "min", "max", "range", "mean", "std", "rms"])

    veg_pct = "-" if cov["vegetation_fraction"] is None else f"{cov['vegetation_fraction']*100:.1f}%"
    kpis = [
        ("Applied peak-to-peak", f"{cor['peak_to_peak_px']} px"),
        ("Max slope", f"{cor['max_abs_slope_px_per_row']} px/row"),
        ("Rows with evidence", f"{cov['rows_with_evidence']} ({cov['coverage_fraction']*100:.0f}%)"),
        ("Edge chains", f"{mea['n_chains']}  ({mea['n_samples']} samples)"),
        ("Vegetation masked", veg_pct),
    ]
    if vib:
        kpis.append(("Gyro dominant", f"{vib['gyro_dominant_hz']} Hz"))
        kpis.append(("Correction dominant", f"{vib['correction_dominant_hz']} Hz"))
    kpi_html = "".join(
        f'<div class="kpi"><span class="kv">{v}</span><span class="kl">{k}</span></div>'
        for k, v in kpis)

    band_html = "  ".join(f"{b}: {n}" for b, n in mea["samples_per_band"].items()) or "-"
    gps_meta = ""
    if cap.get("lat") is not None and cap.get("lon") is not None:
        gps_meta = (f" &middot; {cap['lat']:.6f}, {cap['lon']:.6f}"
                    + (f" &middot; {cap['alt_m']} m" if cap.get("alt_m") else ""))

    if vib:
        ax = vib["per_axis"]
        vib_tbl = _table(
            [(a, [ax[a]["rate_rms_dps"], ax[a]["rate_peak_dps"],
                  ax[a]["angle_full_ptp_deg"], ax[a]["angle_vib_ptp_deg"],
                  ax[a]["dominant_hz"]])
             for a in ("wx", "wy", "wz")],
            ["rate rms deg/s", "rate peak deg/s", "full angle ptp deg",
             "vib angle ptp deg", "dominant Hz"])
        gd, cd = vib["gyro_dominant_hz"], vib["correction_dominant_hz"]
        if gd and cd and cd < 0.8 * gd:
            rel = (f'The gyro rate peaks at <b>{gd} Hz</b>; the correction peaks '
                   f'lower, at <b>{cd} Hz</b> &mdash; expected, because the '
                   f'displacement du &prop; (angular rate)/f weights lower '
                   f'frequencies than the rate itself.')
        elif gd and cd and cd > 1.25 * gd:
            rel = (f'The correction&rsquo;s dominant <b>{cd} Hz</b> sits above the '
                   f'gyro rate&rsquo;s <b>{gd} Hz</b>.')
        elif gd and cd:
            rel = (f'The gyro rate (<b>{gd} Hz</b>) and the correction '
                   f'(<b>{cd} Hz</b>) share a dominant frequency.')
        else:
            rel = ''
        imp, meas = vib["vibration_implied_ptp_px"], vib["measured_peak_to_peak_px"]
        if imp and meas and meas > 0 and 0.4 <= imp / meas <= 2.5:
            amp_phrase = ('&mdash; the same order of magnitude, an independent '
                          'sanity check (not a validation)')
        elif imp and meas and meas > 0:
            amp_phrase = (f'&mdash; a factor of ~{imp / meas:.1f}&times; apart; the '
                          f'gyro is an uncalibrated witness, so treat this as a '
                          f'loose bound only')
        else:
            amp_phrase = '(reported for comparison)'
        vib_note = (
            f'<p class="note">The camera recorded <b>{vib["n_imu_samples"]}</b> '
            f'gyro samples at {vib["imu_frequency_hz"]} Hz over a '
            f'{vib["window_ms"]} ms window that brackets the {vib["readout_ms"]} ms '
            f'rolling-shutter readout (the readout&rsquo;s exact position within the '
            f'window is assumed centred, not measured). With the slow platform drift '
            f'removed, the largest of the three uncalibrated axes gives a '
            f'vibration-band angular excursion implying a horizontal shift of order '
            f'<b>{imp} px</b> peak-to-peak (f&middot;&Delta;&theta;<sub>vib</sub>, an '
            f'upper bound), against a measured applied peak-to-peak of '
            f'<b>{meas} px</b> {amp_phrase}. {rel} {vib["note"]}</p>')
        vib_section = f"""
    <section>
      <h2>4 &middot; Airframe vibration <span class="sub">what the camera physically recorded</span></h2>
      <img src="data:image/png;base64,{figs['vibration']}" alt="vibration">
      {vib_note}
      {vib_tbl}
    </section>"""
    else:
        vib_section = f"""
    <section>
      <h2>4 &middot; Airframe vibration</h2>
      <p class="note warn">No usable gyro record for this capture ({gyro_err}).</p>
    </section>"""

    return f"""<meta charset="utf-8">
<title>PLUMB QC &middot; {cap['flight']} #{cap['number']:04d}</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing: border-box; }}
  body {{ margin:0; background:{_BG}; color:{_FG};
         font:14px/1.55 -apple-system,Segoe UI,Roboto,sans-serif;
         font-variant-numeric: tabular-nums; }}
  .wrap {{ max-width: 1180px; margin:0 auto; padding: 28px 22px 60px; }}
  header {{ border-bottom:1px solid {_GRID}; padding-bottom:16px; margin-bottom:8px; }}
  h1 {{ font-size:20px; margin:0 0 4px; letter-spacing:.3px; }}
  h1 span {{ color:{_ACCENT}; }}
  .meta {{ color:{_MUTE}; font-size:12.5px; }}
  .kpis {{ display:flex; flex-wrap:wrap; gap:10px; margin:18px 0 4px; }}
  .kpi {{ background:{_PANEL}; border:1px solid {_GRID}; border-radius:8px;
          padding:10px 14px; min-width:150px; }}
  .kv {{ display:block; font-size:18px; color:#fff; font-weight:600; }}
  .kl {{ display:block; font-size:11px; color:{_MUTE}; text-transform:uppercase;
         letter-spacing:.6px; margin-top:2px; }}
  section {{ margin-top:30px; }}
  h2 {{ font-size:15px; border-left:3px solid {_ACCENT}; padding-left:10px;
        margin:0 0 12px; }}
  h2 .sub {{ color:{_MUTE}; font-weight:400; font-size:12.5px; border:0; }}
  img {{ max-width:100%; border:1px solid {_GRID}; border-radius:8px;
         background:{_BG}; margin:4px 0; }}
  table {{ border-collapse:collapse; margin:10px 0; font-size:12.5px;
           overflow-x:auto; display:block; }}
  th,td {{ border:1px solid {_GRID}; padding:5px 10px; text-align:right; }}
  thead th {{ color:{_ACCENT}; font-weight:600; }}
  tbody th {{ text-align:left; color:{_FG}; font-weight:500; }}
  td {{ color:{_FG}; }}
  .note {{ color:{_MUTE}; font-size:12.5px; max-width:900px; }}
  .note b {{ color:{_FG}; }}
  .warn {{ color:{_DU}; }}
  .ba-tools {{ display:flex; align-items:center; gap:16px; margin:6px 0 10px; flex-wrap:wrap; }}
  .ba-btn {{ background:{_PANEL}; color:{_FG}; border:1px solid {_GRID}; border-radius:6px;
             padding:5px 12px; cursor:pointer; font-size:12.5px; }}
  .ba-btn:hover {{ border-color:{_ACCENT}; }}
  .ba-zl {{ color:{_MUTE}; font-size:12px; display:flex; align-items:center; gap:6px; }}
  .ba-read {{ color:{_ACCENT}; font-variant-numeric:tabular-nums; font-size:12.5px; }}
  .ba-wrap {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; }}
  .ba-pane {{ position:relative; overflow:hidden; border:1px solid {_GRID};
              border-radius:8px; background:#000; cursor:grab; }}
  .ba-pane:active {{ cursor:grabbing; }}
  .ba-pane img {{ position:absolute; top:0; left:0; width:100%; height:100%;
                  margin:0; border:0; border-radius:0; transform-origin:0 0;
                  will-change:transform; user-select:none; }}
  .ba-tag {{ position:absolute; top:6px; left:6px; z-index:3; font-size:11px; color:#fff;
             background:rgba(0,0,0,.55); padding:2px 7px; border-radius:4px; letter-spacing:.4px; }}
  .ba-guide {{ position:absolute; left:0; right:0; height:0;
               border-top:1px solid rgba(72,209,192,.55); pointer-events:none; z-index:2; }}
  @media (max-width:820px) {{ .ba-wrap {{ grid-template-columns:1fr; }} }}
  footer {{ margin-top:40px; color:{_MUTE}; font-size:11.5px;
            border-top:1px solid {_GRID}; padding-top:14px; }}
</style>
<div class="wrap">
  <header>
    <h1>PLUMB rolling-shutter QC &middot; <span>{cap['flight']} #{cap['number']:04d}</span></h1>
    <div class="meta">{cap['rgb']} &middot; {cap['width']}&times;{cap['height']} px &middot;
      line {cap['line_time_us']} &micro;s &middot; readout {cap['readout_ms']} ms{gps_meta}</div>
  </header>

  <div class="kpis">{kpi_html}</div>

  {viewer_html}

  <section>
    <h2>1 &middot; Applied correction <span class="sub">the per-row horizontal shift warped into the image</span></h2>
    <img src="data:image/png;base64,{figs['correction']}" alt="correction">
  </section>

  <section>
    <h2>2 &middot; Measured displacement, trend &amp; residual <span class="sub">measure, don't model</span></h2>
    <img src="data:image/png;base64,{figs['distributions']}" alt="distributions">
    <img src="data:image/png;base64,{figs['chains']}" alt="chains">
    {dist_tbl}
  </section>

  <section>
    <h2>3 &middot; Coverage <span class="sub">where the evidence was</span></h2>
    <img src="data:image/png;base64,{figs['coverage']}" alt="coverage">
    <p class="note">Samples per band &mdash; {band_html}. Zone rows with evidence:
      {cov['zone_rows']}. Vegetation-masked area: {veg_pct}
      (edges in wind-swayed canopy are excluded).</p>
  </section>

  {vib_section}

  <section>
    <h2>5 &middot; Before / after <span class="sub">vision is the golden standard</span></h2>
    <img src="data:image/png;base64,{figs['before_after']}" alt="before after">
    <p class="note">This crop is deliberately the <b>most demonstrative</b> location in
      the frame &mdash; the strongest scene edge where the correction varies most &mdash;
      so the visible bend is an upper bound on how much any single edge moves, not a
      typical patch. Most of the frame is corrected by less.</p>
  </section>

  <footer>
    PLUMB &mdash; Per-Line Undistortion with Multispectral Bands. This report
    observes the restoration; it does not alter it. Full statistics in
    <code>report.json</code>; row-wise data in <code>rows.csv</code>.
  </footer>
</div>"""


def build_report(report_dir: str, debug: dict, verbose: bool = True,
                 save_data: bool = True, viewer: bool = True,
                 viewer_px: int = 2400) -> str:
    """Write the QC report folder for one restored capture.

    Parameters
    ----------
    report_dir : output folder (created if needed)
    debug      : dict produced inside ``restore_capture`` holding
                 flight_dir, num, files, und, corrected, veg, samples,
                 chain_diag, row_du, row_z, sigs, corrsig.
    save_data  : also write ``intermediates.npz`` (all reconstructable arrays:
                 row_du/row_z/sigs/corrsig/veg, pooled samples, per-chain
                 du/trend/residual, and the gyro record). Default True.
    viewer     : embed the interactive synced-pan/zoom before/after panes.
    viewer_px  : max width of the two embedded images (detail vs file size).

    Returns the path to ``report.html``. Also writes ``thumb.jpg`` (for the
    campaign cover page, see :func:`build_index`).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(report_dir, exist_ok=True)
    g, gyro_err = _gyro_diag(debug["files"])
    gsig = _global_signal(debug["corrsig"])

    # Build figures one at a time, each isolated: a single failing figure must
    # neither leak the ones already built (pyplot keeps them in global state,
    # which accumulates across a thousands-capture batch) nor abort the report.
    builders = [
        ("correction", lambda: _fig_correction(debug["row_du"], debug["row_z"],
                                               debug["sigs"], debug["corrsig"])),
        ("distributions", lambda: _fig_distributions(debug["chain_diag"] or [])),
        ("chains", lambda: _fig_chains(debug["chain_diag"] or [])),
        ("coverage", lambda: _fig_coverage(debug["samples"], debug["row_du"],
                                           debug["row_z"], debug["chain_diag"],
                                           debug["veg"])),
        ("before_after", lambda: _fig_before_after(debug["und"],
                                                   debug["corrected"],
                                                   debug["corrsig"])),
    ]
    if g is not None:
        builders.append(("vibration", lambda: _fig_vibration(g, gsig)))

    _blank = base64.b64encode(
        cv2.imencode(".png", np.zeros((1, 1, 3), np.uint8))[1].tobytes()
    ).decode("ascii")
    figs_b64 = {}
    for name, build in builders:
        fig = None
        try:
            fig = build()
            figs_b64[name] = _fig_b64(fig)
            fig.savefig(os.path.join(report_dir, f"fig_{name}.png"), dpi=110,
                        facecolor=_BG, bbox_inches="tight", pad_inches=0.15)
        except Exception as e:                   # keep the rest of the report
            if verbose:
                print(f"  report figure '{name}' failed: {e}")
            figs_b64[name] = _blank
        finally:
            if fig is not None:
                plt.close(fig)

    stats = _collect_stats(debug, g)
    with open(os.path.join(report_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)

    _write_csv(os.path.join(report_dir, "rows.csv"), debug)

    # thumbnail for the campaign cover page
    cv2.imwrite(os.path.join(report_dir, "thumb.jpg"),
                cv2.resize(debug["corrected"], (256, int(256 * RGB_H / RGB_W)),
                           interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 78])

    if save_data:
        try:
            _save_intermediates(os.path.join(report_dir, "intermediates.npz"),
                                debug, g)
        except Exception as e:                       # never let it kill the report
            if verbose:
                print(f"  intermediates.npz failed: {e}")

    viewer_html = ""
    if viewer:
        try:
            viewer_html = _viewer_section(debug["und"], debug["corrected"],
                                          debug["sigs"], viewer_px)
        except Exception as e:
            if verbose:
                print(f"  interactive viewer failed: {e}")

    html = _html(stats, figs_b64, gyro_err, viewer_html)
    html_path = os.path.join(report_dir, "report.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html)
    if verbose:
        print(f"report: {stats['measurement']['n_chains']} chains, "
              f"{stats['coverage']['rows_with_evidence']} rows, "
              f"applied ptp {stats['correction']['peak_to_peak_px']} px -> {html_path}")
    return html_path


def _write_csv(path, debug):
    row_du = debug["row_du"]
    row_z = debug["row_z"]
    sigs = debug["sigs"]
    gsig = _global_signal(debug["corrsig"])
    per_row = np.zeros(RGB_H, int)
    for y, blk in debug["samples"].items():
        yi = int(y)
        if 0 <= yi < RGB_H:
            per_row[yi] += len(blk)
    with open(path, "w", encoding="utf-8") as f:
        f.write("row,row_du,z0,z1,z2,z3,applied_center,n_samples\n")
        for r in range(RGB_H):
            def c(x):
                return "" if not np.isfinite(x) else f"{x:.4f}"
            f.write(f"{r},{c(row_du[r])},{c(sigs[0][r])},{c(sigs[1][r])},"
                    f"{c(sigs[2][r])},{c(sigs[3][r])},{gsig[r]:.4f},{per_row[r]}\n")


# ------------------------------------------------------------- campaign cover
def _flight_hue(name):
    """Stable hue [0,360) from a flight name, for the cover-page colour key."""
    h = 0
    for ch in str(name):
        h = (h * 131 + ord(ch)) & 0xFFFFFFFF
    return h % 360


def build_index(out_root: str, verbose: bool = True) -> str | None:
    """Write a campaign cover page (``index.html``) that places every capture's
    thumbnail at its GPS lat/lon and links to that capture's report.

    Scans ``out_root`` recursively for the ``report.json`` + ``thumb.jpg`` that
    :func:`build_report` writes. Thumbnails are referenced by relative path (the
    page stays small and opens over ``file://`` with no server). Returns the
    index path, or None if no reports were found.
    """
    import glob

    items = []
    for jp in glob.glob(os.path.join(out_root, "**", "report.json"), recursive=True):
        rdir = os.path.dirname(jp)
        if not os.path.exists(os.path.join(rdir, "thumb.jpg")):
            continue
        try:
            st = json.load(open(jp, encoding="utf-8"))
        except Exception:
            continue
        cap = st.get("capture", {})
        rel = os.path.relpath(rdir, out_root).replace("\\", "/")
        items.append(dict(
            flight=cap.get("flight", ""), num=cap.get("number"),
            lat=cap.get("lat"), lon=cap.get("lon"), alt=cap.get("alt_m"),
            ptp=(st.get("correction") or {}).get("peak_to_peak_px"),
            cov=(st.get("coverage") or {}).get("coverage_fraction"),
            href=rel + "/report.html", thumb=rel + "/thumb.jpg"))
    if not items:
        if verbose:
            print(f"build_index: no reports under {out_root}")
        return None

    geo = [it for it in items if it["lat"] is not None and it["lon"] is not None]
    lats = [it["lat"] for it in geo]
    lons = [it["lon"] for it in geo]
    if geo:
        la0, la1 = min(lats), max(lats)
        lo0, lo1 = min(lons), max(lons)
        clat = math.cos(math.radians((la0 + la1) / 2.0))
        dlat = max(la1 - la0, 1e-6)
        dlon = max((lo1 - lo0) * clat, 1e-6)          # lon compressed by cos(lat)
        aspect = min(max(dlat / dlon, 0.4), 1.6)      # map-box height / width
    PAD = 0.06                                        # inset so edge dots aren't clipped
    flights = sorted({it["flight"] for it in items})
    hue = {fl: _flight_hue(fl) for fl in flights}

    dots = []
    for it in geo:
        x = PAD + (1 - 2 * PAD) * (it["lon"] - lo0) / max(lo1 - lo0, 1e-9)
        y = PAD + (1 - 2 * PAD) * (la1 - it["lat"]) / max(la1 - la0, 1e-9)  # north up
        h = hue[it["flight"]]
        ptp = it["ptp"]
        cov = it["cov"]
        tip = (f"{it['flight']} #{it['num']:04d}\\n"
               f"{it['lat']:.6f}, {it['lon']:.6f}"
               + (f"\\napplied {ptp} px ptp" if ptp is not None else "")
               + (f"\\ncoverage {cov*100:.0f}%" if cov is not None else ""))
        dots.append(
            f'<a class="dot" style="left:{x*100:.3f}%;top:{y*100:.3f}%;'
            f'--h:{h}" href="{it["href"]}" title="{tip}">'
            f'<img loading="lazy" src="{it["thumb"]}" alt="">'
            f'<span class="cap">#{it["num"]:04d}</span></a>')

    nogeo = [it for it in items if it["lat"] is None or it["lon"] is None]
    nogeo_html = ""
    if nogeo:
        cards = "".join(
            f'<a class="ng" href="{it["href"]}" title="{it["flight"]} #{it["num"]:04d}">'
            f'<img loading="lazy" src="{it["thumb"]}" alt=""><span>#{it["num"]:04d}</span></a>'
            for it in nogeo)
        nogeo_html = (f'<h2>Without GPS ({len(nogeo)})</h2>'
                      f'<div class="ngwrap">{cards}</div>')

    legend = "".join(
        f'<span class="lg"><i style="--h:{hue[fl]}"></i>{fl}</span>' for fl in flights)
    extent = (f"lat {la0:.5f}&ndash;{la1:.5f} &middot; lon {lo0:.5f}&ndash;{lo1:.5f}"
              if geo else "no GPS")
    map_html = ""
    if geo:
        map_html = f"""
  <div class="mapbox" style="padding-bottom:{aspect*100:.1f}%">
    <div class="maplayer">{''.join(dots)}</div>
    <span class="ax n">N &uarr;</span>
  </div>
  <div class="meta">{extent} &middot; {len(geo)} located</div>"""

    html = f"""<meta charset="utf-8">
<title>PLUMB campaign &middot; {len(items)} captures</title>
<style>
  :root {{ color-scheme: dark; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:{_BG}; color:{_FG};
         font:14px/1.5 -apple-system,Segoe UI,Roboto,sans-serif; }}
  .wrap {{ max-width:1180px; margin:0 auto; padding:26px 22px 60px; }}
  h1 {{ font-size:20px; margin:0 0 4px; }} h1 span {{ color:{_ACCENT}; }}
  h2 {{ font-size:15px; border-left:3px solid {_ACCENT}; padding-left:10px; margin:26px 0 12px; }}
  .meta {{ color:{_MUTE}; font-size:12.5px; margin-top:8px; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:14px; margin:14px 0; font-size:12px; color:{_MUTE}; }}
  .lg i, .ng-key i {{ display:inline-block; width:10px; height:10px; border-radius:50%;
        margin-right:5px; background:hsl(var(--h) 70% 55%); vertical-align:middle; }}
  .mapbox {{ position:relative; width:100%; height:0; background:
        linear-gradient(0deg,#0b1118,#10171f); border:1px solid {_GRID};
        border-radius:10px; overflow:hidden; }}
  .maplayer {{ position:absolute; inset:0;
        background-image:linear-gradient({_GRID} 1px,transparent 1px),
                         linear-gradient(90deg,{_GRID} 1px,transparent 1px);
        background-size:10% 10%; opacity:1; }}
  .dot {{ position:absolute; width:48px; height:36px; margin:-18px 0 0 -24px;
        transform:translate(0,0); border:2px solid hsl(var(--h) 70% 55%);
        border-radius:4px; overflow:hidden; z-index:1; transition:transform .08s,z-index 0s;
        box-shadow:0 1px 4px rgba(0,0,0,.5); }}
  .dot img {{ width:100%; height:100%; object-fit:cover; display:block; }}
  .dot .cap {{ position:absolute; left:0; right:0; bottom:0; font-size:8px; text-align:center;
        background:rgba(0,0,0,.6); color:#fff; opacity:0; }}
  .dot:hover {{ transform:scale(3.4); z-index:9; border-color:{_ACCENT}; }}
  .dot:hover .cap {{ opacity:1; }}
  .ax {{ position:absolute; color:{_MUTE}; font-size:11px; padding:4px 6px; }}
  .ax.n {{ top:4px; left:50%; transform:translateX(-50%); }}
  .ngwrap {{ display:flex; flex-wrap:wrap; gap:8px; }}
  .ng {{ position:relative; width:96px; border:1px solid {_GRID}; border-radius:6px; overflow:hidden; }}
  .ng img {{ width:100%; display:block; }}
  .ng span {{ position:absolute; left:0; bottom:0; font-size:10px; color:#fff;
        background:rgba(0,0,0,.6); padding:1px 4px; }}
  a {{ text-decoration:none; color:inherit; }}
</style>
<div class="wrap">
  <h1>PLUMB campaign QC &middot; <span>{len(items)} captures</span></h1>
  <div class="meta">Thumbnails placed by GPS &mdash; north up, longitude scaled by cos(lat).
    Click any capture to open its report (interactive before/after inside).</div>
  <div class="legend">{legend}</div>
  {map_html}
  {nogeo_html}
  <footer class="meta" style="margin-top:34px;border-top:1px solid {_GRID};padding-top:14px">
    PLUMB &mdash; Per-Line Undistortion with Multispectral Bands.
  </footer>
</div>"""
    out = os.path.join(out_root, "index.html")
    with open(out, "w", encoding="utf-8") as f:
        f.write(html)
    if verbose:
        print(f"index: {len(items)} captures ({len(geo)} located) -> {out}")
    return out
