"""Image-driven rolling-shutter wobble correction.

Uses the per-row displacement (dx(y), dy(y)) of the wavy RGB measured against
the global-shutter mono band (see xband.py) to build the corrective warp
directly — no gyro needed.

Signal conditioning: the raw per-row displacement mixes
  - the jello wobble we want to remove (periods ~60..300 rows),
  - real slow attitude drift + registration/parallax residue (very smooth),
  - measurement noise (row-to-row).
A smooth trend (cubic-spline-like, cutoff `trend_cutoff_rows`) is removed and a
mild low-pass (`noise_sigma_rows`) suppresses noise; gaps are interpolated and
the correction is feathered to zero across long gaps.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def condition_signal(y_meas: np.ndarray, s_meas: np.ndarray, height: int,
                     trend_cutoff_rows: float = 500.0,
                     noise_sigma_rows: float = 6.0,
                     max_gap_rows: float = 160.0,
                     gain: float = 1.0,
                     block_h: float = 0.0,
                     mad_meas: np.ndarray | None = None,
                     mad_thresh: float = 6.0,
                     max_shift: float = 30.0):
    """Dense per-row wobble signal from sparse noisy measurements.

    block_h: height (rows) of the measurement blocks that produced s_meas.
    The block average multiplies the true signal spectrum by
    sinc(f*block_h); a Wiener-regularized inverse undoes that attenuation
    (only meaningful up to the noise level, hence the regularization).
    mad_meas: per-measurement dispersion (px); rows above mad_thresh are
    treated as gaps. Spikes vs the local running median are dropped too.
    max_shift: hard clip (px) of the final correction.

    Returns (signal[H], weight[H]) where weight in [0,1] feathers the
    correction near data gaps and frame edges.
    """
    from scipy.signal import medfilt

    order = np.argsort(y_meas)
    y_meas = np.asarray(y_meas, float)[order]
    s_meas = np.asarray(s_meas, float)[order]
    ok = np.isfinite(s_meas)
    if mad_meas is not None:
        mad_meas = np.asarray(mad_meas, float)[order]
        ok &= ~(mad_meas > mad_thresh)
    y_meas, s_meas = y_meas[ok], s_meas[ok]
    if len(y_meas) >= 11:
        # despike vs local running median
        med = medfilt(s_meas, 9)
        dev = np.abs(s_meas - med)
        mad_loc = np.median(dev) * 1.4826
        keep = dev <= max(4.0 * mad_loc, 3.0)
        y_meas, s_meas = y_meas[keep], s_meas[keep]
    if len(y_meas) < 10:
        return np.zeros(height), np.zeros(height)

    grid = np.arange(height, dtype=float)
    dense = np.interp(grid, y_meas, s_meas)

    # trend removal: heavy gaussian ~ cutoff/2.355 sigma
    trend = gaussian_filter1d(dense, trend_cutoff_rows / 2.355)
    wob = dense - trend
    # noise suppression
    wob = gaussian_filter1d(wob, max(noise_sigma_rows, 1e-3))

    # Wiener inverse of the block-average low-pass
    if block_h and block_h > 1:
        F = np.fft.rfft(wob)
        f = np.fft.rfftfreq(len(wob), 1.0)          # cycles per row
        Hf = np.sinc(f * block_h)                   # np.sinc includes pi
        inv = Hf / (Hf * Hf + 0.05)
        inv = np.clip(inv, 0.0, 2.5)
        wob = np.fft.irfft(F * inv, n=len(wob))

    # weights: 1 where data nearby, fade over gaps
    idx = np.clip(np.searchsorted(y_meas, grid), 1, len(y_meas) - 1)
    d1 = np.abs(grid - y_meas[idx - 1])
    d2 = np.abs(y_meas[idx] - grid)
    dist = np.minimum(d1, d2)
    w = np.clip(1.5 - dist / max_gap_rows, 0.0, 1.0)
    w = gaussian_filter1d(w, 20.0)
    sig = np.clip(gain * wob * w, -max_shift, max_shift)
    return sig, w


def build_remap_rows(shape, dx_rows: np.ndarray, dy_rows: np.ndarray,
                     strength: float = 1.0, n_iter: int = 3):
    """cv2.remap maps for a pure per-row translation model.

    Convention (matches xband measurement): dx_rows[y] is how far the RGB
    content in input row y is displaced (+x) relative to the reference;
    correction samples the input at x + dx, y + dy with the fixed point on the
    input row y' = y + dy(y').
    """
    H, W = shape[:2]
    dx = strength * np.asarray(dx_rows, float)
    dy = strength * np.asarray(dy_rows, float)
    xs = np.arange(W, dtype=np.float32)

    rows = np.arange(H, dtype=float)
    # scalar fixed point per output row: y' = y + dy(y')
    yq = rows.copy()
    for _ in range(n_iter):
        yq = rows + np.interp(np.clip(yq, 0, H - 1), rows, dy)
    dxq = np.interp(np.clip(yq, 0, H - 1), rows, dx)

    map_y = np.repeat(yq.astype(np.float32)[:, None], W, axis=1)
    map_x = xs[None, :] + dxq.astype(np.float32)[:, None]
    return map_x, map_y


def build_remap_affine(shape, dx_rows, dy_rows, sx_rows, sy_rows,
                       strength: float = 1.0, n_iter: int = 3):
    """Per-row AFFINE warp: dx(x,y) = dx_rows[y] + sx_rows[y]*(x - cx), same
    for dy. Captures the x-dependent (rotational) wobble component that a
    pure per-row translation leaves at the frame edges.

    The fixed point y' = y + dy(x, y') now depends on x, so the maps are
    built row-by-row over full x vectors (cost ~2 s at 4608x3456).
    """
    H, W = shape[:2]
    cx = W / 2.0
    dx = strength * np.asarray(dx_rows, float)
    dy = strength * np.asarray(dy_rows, float)
    sx = strength * np.asarray(sx_rows, float)
    sy = strength * np.asarray(sy_rows, float)
    rows = np.arange(H, dtype=float)
    xs = np.arange(W, dtype=np.float32)
    xrel = (xs - cx).astype(np.float64)

    map_x = np.empty((H, W), np.float32)
    map_y = np.empty((H, W), np.float32)
    for y in range(H):
        yq = np.full(W, float(y))
        for _ in range(n_iter):
            yc = np.clip(yq, 0, H - 1)
            dyq = np.interp(yc, rows, dy) + np.interp(yc, rows, sy) * xrel
            yq = y + dyq
        yc = np.clip(yq, 0, H - 1)
        dxq = np.interp(yc, rows, dx) + np.interp(yc, rows, sx) * xrel
        map_x[y] = xs + dxq.astype(np.float32)
        map_y[y] = yq.astype(np.float32)
    return map_x, map_y


def build_remap_delta(shape, delta_rows: np.ndarray, f: float, pp,
                      strength: float = 1.0, n_iter: int = 3):
    """Warp from dense per-row small-rotation vectors delta_rows (H,3) [rad]
    via the full rotational flow field (see measure_wobble.fit_row_rotations).
    Output pixel (x,y) samples the input at p + D(p, delta(y')) with the
    per-pixel fixed point y' = y + dv(p, delta(y')).
    """
    H, W = shape[:2]
    cx, cy = pp
    d = strength * np.asarray(delta_rows, float)
    xs = np.arange(W, dtype=np.float32)
    u = (xs - cx).astype(np.float64)

    def delta_at(yq):
        yc = np.clip(yq, 0, H - 1)
        i0 = np.floor(yc).astype(int)
        i1 = np.minimum(i0 + 1, H - 1)
        w1 = yc - i0
        return d[i0] * (1 - w1)[:, None] + d[i1] * w1[:, None]

    map_x = np.empty((H, W), np.float32)
    map_y = np.empty((H, W), np.float32)
    for y in range(H):
        v = y - cy
        yq = np.full(W, float(y))
        for _ in range(n_iter):
            dl = delta_at(yq)
            dv = (f + v * v / f) * dl[:, 0] - (u * v / f) * dl[:, 1] - u * dl[:, 2]
            yq = y + dv
        dl = delta_at(yq)
        dv = (f + v * v / f) * dl[:, 0] - (u * v / f) * dl[:, 1] - u * dl[:, 2]
        du = (u * v / f) * dl[:, 0] - (f + u * u / f) * dl[:, 1] + v * dl[:, 2]
        map_x[y] = xs + du.astype(np.float32)
        map_y[y] = (y + dv).astype(np.float32)
    return map_x, map_y


def compose_remaps(mx1, my1, mx2, my2):
    """Total maps for remap(remap(img, m1), m2) applied as ONE remap:
    total(p) = m1(m2(p)), i.e. sample the m1 maps at the m2 positions."""
    import cv2

    mx = cv2.remap(mx1, mx2, my2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    my = cv2.remap(my1, mx2, my2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return mx, my


def correct_image(img, map_x, map_y, interpolation=None):
    import cv2

    if interpolation is None:
        interpolation = cv2.INTER_CUBIC
    return cv2.remap(img, map_x, map_y, interpolation, borderMode=cv2.BORDER_REPLICATE)
