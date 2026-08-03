"""Per-row wobble measurement of a Sequoia RGB against a global-shutter mono
band, with the static lens-mismatch bias field removed.

This is the measurement backend for the image-driven jello correction:
    1. SIFT+RANSAC(+ECC) global homography, mono -> RGB pixels (xband.py)
    2. warp mono to RGB space, correct it with the static bias field
       (per-block median displacement across many captures, see
       analysis/grids/bias_field.npz)
    3. dense thin-block template matching (32-row blocks) against the
       bias-corrected reference, robust per-row median -> dx(y), dy(y)
"""

from __future__ import annotations

import os

import cv2
import numpy as np

from . import bandwarp as xband

# The static bias-field machinery below is not used by the PLUMB pipeline
# (restore_capture passes bias=None); retained for completeness.
DEFAULT_BIAS = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "analysis", "grids", "bias_field.npz")


def load_bias(path: str = None):
    path = path or DEFAULT_BIAS
    z = np.load(path)
    return dict(xc=z["xc"], yc=z["yc"], dx=z["bias_dx"], dy=z["bias_dy"])


def _fill_nan(G0: np.ndarray) -> np.ndarray:
    G = G0.copy()
    for _ in range(60):
        nan = ~np.isfinite(G)
        if not nan.any():
            break
        f = np.where(np.isfinite(G), G, 0.0).astype(np.float32)
        m = np.isfinite(G).astype(np.float32)
        fs = cv2.blur(f, (3, 3))
        ms = cv2.blur(m, (3, 3))
        G[nan & (ms > 0)] = (fs / np.maximum(ms, 1e-6))[nan & (ms > 0)]
    return G


def bias_maps(bias: dict, shape) -> tuple:
    """Dense full-res (BD, BE) bias fields from the block grid."""
    Hh, Ww = shape[:2]
    out = []
    for G0 in (bias["dx"], bias["dy"]):
        G = cv2.GaussianBlur(_fill_nan(G0).astype(np.float32), (0, 0), 1.0)
        gx = np.interp(np.arange(Ww), bias["xc"], np.arange(len(bias["xc"])).astype(float))
        gy = np.interp(np.arange(Hh), bias["yc"], np.arange(len(bias["yc"])).astype(float))
        MX, MY = np.meshgrid(gx.astype(np.float32), gy.astype(np.float32))
        out.append(cv2.remap(G, MX, MY, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE))
    return out[0], out[1]


def measure(rgb: np.ndarray, mono8: np.ndarray, bias: dict | None,
            band_channel: int = 2, block_h: int = 32, block_w: int = 320,
            step_y: int = 8, step_x: int = 160, search: int = 24,
            min_score: float = 0.30, H_full: np.ndarray | None = None,
            pre_blur: float = 1.8, veg_max_frac: float = 0.45,
            max_peak_ratio: float = 0.80):
    """Measure per-row displacement dx(y), dy(y) of rgb vs mono reference.

    Returns dict(y, dx, dy, n_blocks, mad, slope_dx, slope_dy, H, ninl,
    reg_rms). Positive dx: RGB content displaced +x relative to the
    (bias-corrected) global-shutter reference. slope_dx/slope_dy are per-row
    d(dx)/dx slopes (x-dependent wobble; NaN where not estimable). pre_blur
    scale-matches the sharp RGB to the 3.6x-upsampled mono reference.
    """
    if H_full is None:
        H_full, ninl, reg_rms = xband.register_global(rgb, mono8, band_channel)
    else:
        ninl, reg_rms = -1, -1.0
    ref, valid = xband.warp_reference(rgb.shape, mono8, H_full)
    Hh, Ww = rgb.shape[:2]
    gxx, gyy = np.meshgrid(np.arange(Ww, dtype=np.float32),
                           np.arange(Hh, dtype=np.float32))
    if bias is not None:
        BD, BE = bias_maps(bias, rgb.shape)
        ref = cv2.remap(ref, gxx - BD, gyy - BE, cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        valid = cv2.remap(valid.astype(np.uint8), gxx - BD, gyy - BE,
                          cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=0).astype(bool)
    else:
        valid = valid.astype(bool)

    chan = rgb[:, :, band_channel]
    if pre_blur > 0:
        chan = cv2.GaussianBlur(chan, (0, 0), pre_blur)
    a = xband._prep(chan)
    b = xband._prep(ref)
    val_u8 = valid.astype(np.uint8)

    # vegetation mask (excess-green): plants sway in the wind during the ~77 ms
    # between the mono and RGB exposures, so vegetation blocks measure the wind,
    # not the rolling-shutter wobble. Exclude blocks dominated by vegetation.
    veg = None
    if veg_max_frac < 1.0:
        f32 = rgb.astype(np.int16)
        exg = 2 * f32[:, :, 1] - f32[:, :, 2] - f32[:, :, 0]
        veg = (exg > max(20, np.percentile(exg, 60))).astype(np.uint8)
        veg = cv2.blur(veg.astype(np.float32), (31, 31))

    ys, dxs, dys, nbs, mads = [], [], [], [], []
    sxs, sys_ = [], []
    blocks = {}
    n_cand = 0
    n_ambig = 0
    for y0 in range(search, Hh - block_h - search, step_y):
        vals = []
        for x0 in range(search + 8, Ww - block_w - search - 8, step_x):
            if not val_u8[y0 - search:y0 + block_h + search,
                          x0 - search:x0 + block_w + search].all():
                continue
            tpl = a[y0:y0 + block_h, x0:x0 + block_w]
            if tpl.std() < 0.25:
                continue
            if veg is not None and veg[y0 + block_h // 2,
                                       x0 + block_w // 2] > veg_max_frac:
                continue
            win = b[y0 - search:y0 + block_h + search,
                    x0 - search:x0 + block_w + search]
            res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
            _, mv, _, (mx_, my_) = cv2.minMaxLoc(res)
            if (mv < min_score or mx_ in (0, res.shape[1] - 1)
                    or my_ in (0, res.shape[0] - 1)):
                continue
            n_cand += 1
            # periodic-texture guard (corrugated roofs): a competing second
            # peak means the match is ambiguous by one texture period.
            r2m = res.copy()
            r2m[max(0, my_ - 4):my_ + 5, max(0, mx_ - 6):mx_ + 7] = -1
            if r2m.max() > max_peak_ratio * mv:
                n_ambig += 1
                continue
            d = res[my_, mx_ - 1] - 2 * res[my_, mx_] + res[my_, mx_ + 1]
            sdx = (np.clip((res[my_, mx_ - 1] - res[my_, mx_ + 1]) / (2 * d), -1, 1)
                   if abs(d) > 1e-9 else 0.0)
            d = res[my_ - 1, mx_] - 2 * res[my_, mx_] + res[my_ + 1, mx_]
            sdy = (np.clip((res[my_ - 1, mx_] - res[my_ + 1, mx_]) / (2 * d), -1, 1)
                   if abs(d) > 1e-9 else 0.0)
            vals.append((-(mx_ + sdx - search), -(my_ + sdy - search), mv,
                         x0 + block_w / 2.0))
        if len(vals) < 5:
            continue
        v = np.array(vals)
        dxm = np.median(v[:, 0])
        madx = np.median(np.abs(v[:, 0] - dxm)) * 1.4826
        keep = np.abs(v[:, 0] - dxm) < max(3 * madx, 2.0)
        if keep.sum() < 4:
            continue
        ys.append(y0 + block_h / 2)
        dxs.append(float(np.median(v[keep, 0])))
        dys.append(float(np.median(v[keep, 1])))
        nbs.append(int(keep.sum()))
        mads.append(float(madx))
        blocks[y0 + block_h / 2] = v[keep]  # rows of (du, dv, score, x_center)
        # per-row slope across x (x-dependent wobble component): robust
        # Theil-Sen-like estimate from pairwise slopes of kept blocks.
        xk = v[keep, 3] - Ww / 2.0
        if keep.sum() >= 6 and (xk.max() - xk.min()) > 800:
            iu, ju = np.triu_indices(len(xk), k=1)
            span = xk[ju] - xk[iu]
            far = np.abs(span) > 400
            sx = np.median((v[keep, 0][ju] - v[keep, 0][iu])[far] / span[far]) \
                if far.any() else 0.0
            sy = np.median((v[keep, 1][ju] - v[keep, 1][iu])[far] / span[far]) \
                if far.any() else 0.0
        else:
            sx = sy = np.nan
        sxs.append(float(sx))
        sys_.append(float(sy))
    return dict(y=np.array(ys), dx=np.array(dxs), dy=np.array(dys),
                n_blocks=np.array(nbs), mad=np.array(mads),
                slope_dx=np.array(sxs), slope_dy=np.array(sys_),
                blocks=blocks, H=H_full, ninl=ninl, reg_rms=reg_rms,
                ambig_frac=(n_ambig / n_cand) if n_cand else 1.0,
                n_candidates=n_cand)


# Sequoia RGB intrinsics (from the XMP perspective model; constant per camera)
F_PX = 3594.8
PP_PX = (2285.1, 1712.9)

# RGB channel that best matches each mono band spectrally (BGR indexing)
BAND_CHANNEL = {"RED": 2, "GRE": 1, "REG": 2, "NIR": 2}


def load_bias_band(band: str, grids_dir: str | None = None):
    grids_dir = grids_dir or os.path.dirname(DEFAULT_BIAS)
    name = "bias_field.npz" if band == "RED" else f"bias_field_{band}.npz"
    path = os.path.join(grids_dir, name)
    if not os.path.exists(path):
        return None
    z = np.load(path)
    return dict(xc=z["xc"], yc=z["yc"], dx=z["bias_dx"], dy=z["bias_dy"])


def measure_multi(rgb: np.ndarray, monos: dict, biases: dict,
                  H_fulls: dict | None = None, **kw):
    """Pool block measurements from several global-shutter bands.

    monos: {band: mono8}; biases: {band: bias dict or None};
    H_fulls: optional {band: H} to skip re-registration (pass 2).
    Per-band blocks are concatenated per row, then the row aggregates are
    recomputed from the pooled blocks. Returns the same dict shape as
    measure(), plus per-band homographies in ["H_bands"].
    """
    pooled: dict = {}
    H_bands = {}
    ninl_sum, reg_rms_w = 0, []
    cand_sum, ambig_sum = 0, 0
    for band, mono8 in monos.items():
        try:
            m = measure(rgb, mono8, biases.get(band),
                        band_channel=BAND_CHANNEL[band],
                        H_full=(H_fulls or {}).get(band), **kw)
        except (RuntimeError, cv2.error):
            continue
        H_bands[band] = m["H"]
        cand_sum += m.get("n_candidates", 0)
        ambig_sum += round(m.get("ambig_frac", 0) * m.get("n_candidates", 0))
        if m["ninl"] > 0:
            ninl_sum += m["ninl"]
            reg_rms_w.append(m["reg_rms"])
        for y, blk in m["blocks"].items():
            pooled.setdefault(y, []).append(blk)
    if not pooled:
        raise RuntimeError("no band produced measurements")

    ys, dxs, dys, nbs, mads = [], [], [], [], []
    blocks = {}
    for y in sorted(pooled):
        v = np.vstack(pooled[y])
        dxm = np.median(v[:, 0])
        madx = np.median(np.abs(v[:, 0] - dxm)) * 1.4826
        keep = np.abs(v[:, 0] - dxm) < max(3 * madx, 2.0)
        if keep.sum() < 4:
            continue
        ys.append(y)
        dxs.append(float(np.median(v[keep, 0])))
        dys.append(float(np.median(v[keep, 1])))
        nbs.append(int(keep.sum()))
        mads.append(float(madx))
        blocks[y] = v[keep]
    return dict(y=np.array(ys), dx=np.array(dxs), dy=np.array(dys),
                n_blocks=np.array(nbs), mad=np.array(mads), blocks=blocks,
                H=H_bands.get("RED") if "RED" in H_bands else next(iter(H_bands.values())),
                H_bands=H_bands, ninl=int(ninl_sum),
                reg_rms=float(np.mean(reg_rms_w)) if reg_rms_w else -1.0,
                ambig_frac=(ambig_sum / cand_sum) if cand_sum else 1.0,
                n_candidates=cand_sum)


def fit_row_rotations(m: dict, f: float = F_PX, pp=PP_PX):
    """Per-row small-rotation fit from block displacements.

    For each measured row (image v = y - cy fixed), the rotational flow field
        du_i = dX*(u_i*v/f) - dY*(f + u_i^2/f) + dZ*v
        dv_i = dX*(f + v^2/f) - dY*(u_i*v/f)   - dZ*u_i
    is linear in the 3 rotation angles (dX, dY, dZ). Solving both components
    of all blocks jointly per row is far better conditioned than fitting free
    x-slopes: dv's slope pins dZ, dv's constant pins dX, du's constant pins dY.

    Returns dict(y, delta (N,3) rad, resid (N,) px robust residual).
    """
    cx, cy = pp
    ys, deltas, resid = [], [], []
    for y, blk in sorted(m["blocks"].items()):
        if len(blk) < 5:
            continue
        du, dv, sc, xc = blk[:, 0], blk[:, 1], blk[:, 2], blk[:, 3]
        u = xc - cx
        v = y - cy
        n = len(blk)
        A = np.zeros((2 * n, 3))
        b = np.zeros(2 * n)
        A[:n, 0] = u * v / f
        A[:n, 1] = -(f + u * u / f)
        A[:n, 2] = v
        b[:n] = du
        A[n:, 0] = f + v * v / f
        A[n:, 1] = -(u * v / f)
        A[n:, 2] = -u
        b[n:] = dv
        w = np.concatenate([sc, sc])
        for _ in range(2):  # one reweighted pass to shed outliers
            Aw = A * w[:, None]
            coef, *_ = np.linalg.lstsq(Aw, b * w, rcond=None)
            r = b - A @ coef
            s = np.median(np.abs(r)) * 1.4826 + 0.5
            w = np.concatenate([sc, sc]) / (1.0 + (r / (3 * s)) ** 2)
        ys.append(y)
        deltas.append(coef)
        resid.append(float(np.median(np.abs(r))) * 1.4826)
    return dict(y=np.array(ys), delta=np.array(deltas), resid=np.array(resid))
