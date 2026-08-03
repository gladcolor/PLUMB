"""Measure per-row displacement of the wavy rolling-shutter RGB image against
the global-shutter Sequoia mono bands (RED/NIR TIFs).

The mono sensors are global shutter, so their geometry is frozen at a single
instant: any per-row deviation of the RGB relative to a globally-registered
mono band is rolling-shutter wobble (plus smooth lens-difference residuals,
which the caller removes with a low-order trend).

Pipeline
--------
1. Register at the mono sensor's native scale: downsample the RGB red channel
   ~3.6x, SIFT-match against the mono image, RANSAC homography, then scale the
   homography up to full-resolution RGB coordinates.
2. Warp mono into RGB pixel space.
3. Per-row displacement: horizontal strips, each split into blocks; per-block
   normalized cross-correlation (template matching) against the reference with
   a bounded search window; robust median over blocks -> (dx, dy) per strip.
"""

from __future__ import annotations

import cv2
import numpy as np

MONO_SCALE = 3.6  # RGB(4608) / mono(1280)


def load_pair(rgb_path: str, tif_path: str):
    rgb = cv2.imread(rgb_path, cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
    if rgb is None:
        raise IOError(rgb_path)
    mono16 = cv2.imread(tif_path, cv2.IMREAD_UNCHANGED)
    if mono16 is None:
        raise IOError(tif_path)
    lo, hi = np.percentile(mono16, (1, 99.5))
    mono = np.clip((mono16.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1)
    mono8 = (mono * 255).astype(np.uint8)
    return rgb, mono8


def register_global(rgb: np.ndarray, mono8: np.ndarray, band_channel: int = 2):
    """Homography mono->RGB full-res pixel space.

    Matches at mono scale (RGB downsampled) where feature sharpness is
    comparable, then refines with ECC and rescales.
    Returns (H_fullres, n_inliers, rms_px_at_mono_scale).
    """
    g_rgb_small = cv2.resize(
        rgb[:, :, band_channel],
        (mono8.shape[1], int(round(rgb.shape[0] / (rgb.shape[1] / mono8.shape[1])))),
        interpolation=cv2.INTER_AREA,
    )
    sift = cv2.SIFT_create(nfeatures=6000, contrastThreshold=0.02)
    k1, d1 = sift.detectAndCompute(mono8, None)
    k2, d2 = sift.detectAndCompute(g_rgb_small, None)
    if d1 is None or d2 is None:
        raise RuntimeError("no SIFT features")
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    raw = matcher.knnMatch(d1, d2, k=2)
    good = [m for m, n in raw if m.distance < 0.8 * n.distance]
    if len(good) < 30:
        raise RuntimeError(f"too few SIFT matches: {len(good)}")
    p1 = np.float32([k1[m.queryIdx].pt for m in good])
    p2 = np.float32([k2[m.trainIdx].pt for m in good])
    H_small, mask = cv2.findHomography(p1, p2, cv2.RANSAC, 2.5)
    if H_small is None:
        raise RuntimeError("homography failed")
    inl = mask.ravel().astype(bool)
    if inl.sum() < 25:
        raise RuntimeError(f"too few inliers: {inl.sum()}")
    proj = cv2.perspectiveTransform(p1[inl][:, None, :], H_small)[:, 0, :]
    rms = float(np.sqrt(np.mean(np.sum((proj - p2[inl]) ** 2, axis=1))))

    # ECC refinement at mono scale on lightly blurred images
    try:
        a = cv2.GaussianBlur(mono8.astype(np.float32) / 255.0, (0, 0), 1.0)
        b = cv2.GaussianBlur(g_rgb_small.astype(np.float32) / 255.0, (0, 0), 1.0)
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 60, 1e-5)
        # template=mono(a), input=rgb(b): ECC finds W with input(W x) ~= template(x)
        # i.e. W maps mono coords -> rgb coords, same direction as H_small.
        _, H_ecc = cv2.findTransformECC(
            a, b, H_small.astype(np.float32), cv2.MOTION_HOMOGRAPHY, crit, None, 5
        )
        # Accept only if it stays close to the RANSAC solution.
        if np.max(np.abs(H_ecc - H_small)) < 0.15 * max(1.0, np.max(np.abs(H_small))):
            H_small = H_ecc.astype(np.float64)
    except cv2.error:
        pass

    scale = rgb.shape[1] / mono8.shape[1]
    S = np.diag([scale, scale, 1.0])
    H_full = S @ H_small @ np.diag([1.0, 1.0, 1.0])
    return H_full, int(inl.sum()), rms


def warp_reference(rgb_shape, mono8: np.ndarray, H_full: np.ndarray):
    Hh, Ww = rgb_shape[:2]
    ref = cv2.warpPerspective(mono8, H_full, (Ww, Hh), flags=cv2.INTER_CUBIC)
    valid = cv2.warpPerspective(
        np.full(mono8.shape, 255, np.uint8), H_full, (Ww, Hh)
    ) > 128
    return ref, valid


def _prep(im: np.ndarray) -> np.ndarray:
    """Bandpass: remove local mean (illumination/vignetting), keep structure."""
    f = im.astype(np.float32)
    lo = cv2.GaussianBlur(f, (0, 0), 12)
    hp = f - lo
    s = cv2.GaussianBlur(hp * hp, (0, 0), 12) ** 0.5 + 1.0
    return hp / s


def per_row_displacement(rgb: np.ndarray, mono8: np.ndarray, H_full: np.ndarray,
                         band_channel: int = 2, strip: int = 64, step: int = 16,
                         search: int = 60, block_w: int = 384,
                         min_blocks: int = 4):
    """Robust per-strip (dx, dy): rgb(x,y) ~= ref(x - dx(y), y - dy(y)).

    Template matching per block with +-search px window, median over blocks.
    Returns dict of arrays: y, dx, dy, spread, n_blocks.
    """
    Hh, Ww = rgb.shape[:2]
    ref, valid = warp_reference(rgb.shape, mono8, H_full)
    a_full = _prep(rgb[:, :, band_channel])   # moving image
    b_full = _prep(ref)                       # reference

    ys, dxs, dys, spreads, nbl = [], [], [], [], []
    for y0 in range(search, Hh - strip - search, step):
        dx_blocks, dy_blocks = [], []
        for x0 in range(search + 32, Ww - block_w - search - 32, block_w):
            if not valid[y0 - search : y0 + strip + search,
                         x0 - search : x0 + block_w + search].all():
                continue
            tpl = a_full[y0 : y0 + strip, x0 : x0 + block_w]
            if tpl.std() < 0.25:      # low texture
                continue
            win = b_full[y0 - search : y0 + strip + search,
                         x0 - search : x0 + block_w + search]
            res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
            _, mv, _, ml = cv2.minMaxLoc(res)
            if mv < 0.25:
                continue
            mx_, my_ = ml
            # subpixel parabola
            def sub(r, cx_, cy_):
                dx_ = dy_ = 0.0
                if 0 < cx_ < r.shape[1] - 1:
                    d = r[cy_, cx_ - 1] - 2 * r[cy_, cx_] + r[cy_, cx_ + 1]
                    if abs(d) > 1e-9:
                        dx_ = np.clip((r[cy_, cx_ - 1] - r[cy_, cx_ + 1]) / (2 * d), -1, 1)
                if 0 < cy_ < r.shape[0] - 1:
                    d = r[cy_ - 1, cx_] - 2 * r[cy_, cx_] + r[cy_ + 1, cx_]
                    if abs(d) > 1e-9:
                        dy_ = np.clip((r[cy_ - 1, cx_] - r[cy_ + 1, cx_]) / (2 * d), -1, 1)
                return dx_, dy_
            sdx, sdy = sub(res, mx_, my_)
            # template found at window offset (mx_, my_): ref position of rgb block
            dx_blocks.append((mx_ + sdx) - search)
            dy_blocks.append((my_ + sdy) - search)
        if len(dx_blocks) < min_blocks:
            continue
        dxb = np.array(dx_blocks); dyb = np.array(dy_blocks)
        ys.append(y0 + strip / 2.0)
        dxs.append(np.median(dxb))
        dys.append(np.median(dyb))
        spreads.append(float(np.median(np.abs(dxb - np.median(dxb)))) * 1.4826)
        nbl.append(len(dxb))
    out = {
        "y": np.array(ys), "dx": np.array(dxs), "dy": np.array(dys),
        "spread": np.array(spreads), "n_blocks": np.array(nbl),
    }
    # NOTE: block found at ref offset means rgb content sits at ref(x + d)?
    # Convention check: res location (search, search) => zero displacement.
    # ml > search => the rgb template matches ref content shifted +: the same
    # scene feature lies at LARGER x in ref => rgb(x,y) ~= ref(x + dx_raw, ...).
    # We negate so that positive dx means the RGB content is displaced +x
    # relative to the reference: rgb(x + dx) ~= ref(x).
    out["dx"] = -out["dx"]
    out["dy"] = -out["dy"]
    return out


def block_grid_displacement(rgb: np.ndarray, mono8: np.ndarray, H_full: np.ndarray,
                            band_channel: int = 2, block_h: int = 64, block_w: int = 320,
                            step_y: int = 32, step_x: int = 320, search: int = 80,
                            min_score: float = 0.2):
    """Displacement measured on a FIXED block grid (same grid for every capture,
    so per-block static lens-mismatch bias can be median-ed out across captures).

    Returns dict with 2D grids: xc, yc (block centers), dx, dy (NaN where
    invalid), score. Convention as per_row_displacement: positive dx = RGB
    content displaced +x relative to reference.
    """
    Hh, Ww = rgb.shape[:2]
    ref, valid = warp_reference(rgb.shape, mono8, H_full)
    a_full = _prep(rgb[:, :, band_channel])
    b_full = _prep(ref)

    xs0 = np.arange(search + 16, Ww - block_w - search - 16, step_x)
    ys0 = np.arange(search + 16, Hh - block_h - search - 16, step_y)
    nx, ny = len(xs0), len(ys0)
    DX = np.full((ny, nx), np.nan)
    DY = np.full((ny, nx), np.nan)
    SC = np.zeros((ny, nx))
    for i, y0 in enumerate(ys0):
        for j, x0 in enumerate(xs0):
            if not valid[y0 - search : y0 + block_h + search,
                         x0 - search : x0 + block_w + search].all():
                continue
            tpl = a_full[y0 : y0 + block_h, x0 : x0 + block_w]
            if tpl.std() < 0.25:
                continue
            win = b_full[y0 - search : y0 + block_h + search,
                         x0 - search : x0 + block_w + search]
            res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
            _, mv, _, (mx_, my_) = cv2.minMaxLoc(res)
            if mv < min_score or mx_ in (0, res.shape[1] - 1) or my_ in (0, res.shape[0] - 1):
                continue
            d = res[my_, mx_ - 1] - 2 * res[my_, mx_] + res[my_, mx_ + 1]
            sdx = np.clip((res[my_, mx_ - 1] - res[my_, mx_ + 1]) / (2 * d), -1, 1) if abs(d) > 1e-9 else 0.0
            d = res[my_ - 1, mx_] - 2 * res[my_, mx_] + res[my_ + 1, mx_]
            sdy = np.clip((res[my_ - 1, mx_] - res[my_ + 1, mx_]) / (2 * d), -1, 1) if abs(d) > 1e-9 else 0.0
            DX[i, j] = -((mx_ + sdx) - search)
            DY[i, j] = -((my_ + sdy) - search)
            SC[i, j] = mv
    return {
        "xc": xs0 + block_w / 2.0, "yc": ys0 + block_h / 2.0,
        "dx": DX, "dy": DY, "score": SC,
    }


def detrend(y: np.ndarray, sig: np.ndarray, deg: int = 3, w: np.ndarray | None = None):
    """Remove low-order polynomial trend; returns (wobble, trend)."""
    x = (y - y.mean()) / max(y.std(), 1.0)
    V = np.vander(x, deg + 1)
    if w is not None:
        Vw = V * w[:, None]
        coef, *_ = np.linalg.lstsq(Vw, sig * w, rcond=None)
    else:
        coef, *_ = np.linalg.lstsq(V, sig, rcond=None)
    trend = V @ coef
    return sig - trend, trend
