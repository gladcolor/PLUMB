"""Edge-guided wobble measurement (complements block matching).

For every image row, locate strong, locally-unique vertical-gradient peaks in
the bias-corrected global-shutter reference and find the matching peak in the
RGB row within a small search window. The x-deviation of the RGB edge from
its reference position is a direct, high-SNR sample of the rolling-shutter
displacement du at that (u, v) â€” precisely at the scene edges where wobble is
visible. Works on structure boundaries even when there is no area texture for
block matching (vegetation-dominated scenes with a single wall, etc.).
"""

from __future__ import annotations

import cv2
import numpy as np

from .constants import CORRECTION_SMOOTH_ROWS


def smooth_correction(sig: np.ndarray,
                      sigma_rows: float = CORRECTION_SMOOTH_ROWS,
                      mode: str = "reflect") -> np.ndarray:
    """Low-pass a per-row correction/displacement signal to suppress the
    sub-pixel edge-match noise before it is warped into the image.

    Every per-row ``du`` is a sub-pixel (parabolic) estimate of one edge match,
    carrying a few tenths of a pixel of *independent* row-to-row noise. Applied
    straight to the image, that noise becomes high-frequency vertical jitter and
    shows up as aliasing along the corrected edges. A light Gaussian along the
    rows removes it while leaving the jello band untouched: the wobble period is
    91-135 rows, an order of magnitude slower than the default
    ``sigma_rows = 3`` smoother.

    Parameters
    ----------
    sig : 1-D array
        Per-row signal (e.g. the densified row-median correction, or a single
        chain's residual).
    sigma_rows : float
        Gaussian std in rows. ``0`` (or negative) disables smoothing and returns
        a float copy unchanged.
    mode : str
        Boundary handling passed to ``scipy.ndimage.gaussian_filter1d``.

    Returns
    -------
    np.ndarray
        The smoothed signal, same length as ``sig``.
    """
    from scipy.ndimage import gaussian_filter1d
    a = np.asarray(sig, dtype=float)
    if sigma_rows and sigma_rows > 1e-3:
        return gaussian_filter1d(a, float(sigma_rows), mode=mode)
    return a


def _row_peaks(grad_row: np.ndarray, min_mag: float, uniq_win: int):
    """Indices of local-max |gradient| peaks that dominate their window."""
    g = np.abs(grad_row)
    idx = np.flatnonzero((g[1:-1] >= g[:-2]) & (g[1:-1] > g[2:]) &
                         (g[1:-1] > min_mag)) + 1
    keep = []
    for i in idx:
        lo, hi = max(0, i - uniq_win), min(len(g), i + uniq_win + 1)
        w = g[lo:hi].copy()
        # zero the peak AND its own shoulders (gradient ridge is several px
        # wide after blurring) before looking for a rival edge
        w[max(0, i - lo - 4):i - lo + 5] = 0
        if w.max() < 0.7 * g[i]:           # locally unique (no rival edge)
            keep.append(i)
    return keep


def edge_samples(rgb_chan: np.ndarray, ref_fixed: np.ndarray,
                 valid: np.ndarray, search: int = 12, step_y: int = 2,
                 min_mag_pct: float = 97.0, uniq_win: int = 18,
                 blur: float = 1.6, veg: np.ndarray | None = None,
                 veg_max: float = 0.45, prior: np.ndarray | None = None,
                 prior_cap: int = 35):
    """Per-row edge correspondences.

    veg: optional smoothed vegetation-fraction map; edges in windy canopy move
    between the mono and RGB exposures and are skipped.
    prior: optional per-row du prediction (length H, NaN where unknown). The
    RGB-side search window is re-centred on it, so excursions larger than
    ``search`` become measurable while the window stays tight (predict-then-
    verify). Rows without a prior behave exactly as before.
    Returns dict {row_y: array of (du, dv=nan, weight, x_center)} shaped like
    measure_wobble blocks (dv unavailable for vertical edges).
    """
    a = cv2.GaussianBlur(rgb_chan.astype(np.float32), (0, 0), blur)
    b = cv2.GaussianBlur(ref_fixed.astype(np.float32), (0, 0), blur)
    ga = cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)
    gb = cv2.Sobel(b, cv2.CV_32F, 1, 0, ksize=3)
    min_mag = np.percentile(np.abs(gb[valid]), min_mag_pct)

    H, W = a.shape
    out: dict = {}
    for y in range(8, H - 8, step_y):
        if not valid[y].any():
            continue
        row_b = gb[y]
        row_a = ga[y]
        # per-row prior (1D) or per-row/column prior field (2D); NaN -> 0
        prow, c1 = None, 0.0
        if prior is not None and y < prior.shape[0]:
            prow = prior[y] if prior.ndim == 2 else None
            c1 = prior[y] if prior.ndim == 1 else 0.0
        samples = []
        for xr in _row_peaks(row_b, min_mag, uniq_win):
            if xr < search + 2 or xr >= W - search - 2:
                continue
            c = 0
            if prior is not None:
                cv_ = prow[xr] if prow is not None else c1
                # recentre only when the prediction is large enough to matter:
                # small excursions are already inside the classic window, so a
                # small-but-wrong prior would add risk without benefit
                if np.isfinite(cv_) and abs(cv_) >= 5.0:
                    c = int(round(np.clip(cv_, -prior_cap, prior_cap)))
            if xr + c < search + 2 or xr + c >= W - search - 2:
                continue
            if not valid[y, xr - search:xr + search + 1].all():
                continue
            if veg is not None and veg[y, xr] > veg_max:
                continue
            sign = np.sign(row_b[xr])
            lo, hi = xr + c - search, xr + c + search + 1
            seg = row_a[lo:hi] * sign
            j = int(np.argmax(seg))
            if seg[j] < 0.5 * abs(row_b[xr]) or j in (0, len(seg) - 1):
                continue
            # local uniqueness in the RGB too
            seg2 = seg.copy()
            seg2[max(0, j - 4):j + 5] = 0
            if seg2.max() > 0.75 * seg[j]:
                continue
            den = seg[j - 1] - 2 * seg[j] + seg[j + 1]
            sub = np.clip((seg[j - 1] - seg[j + 1]) / (2 * den), -1, 1) \
                if abs(den) > 1e-9 else 0.0
            du = (lo + j + sub) - xr
            w = min(abs(row_b[xr]) / (min_mag * 3), 1.0)
            samples.append((du, np.nan, w, float(xr)))
        if samples:
            out[float(y)] = np.array(samples)
    return out


def edge_samples_from_maps(rgb_chan: np.ndarray, ref_fixed: np.ndarray,
                           ea_map: np.ndarray, eb_map: np.ndarray,
                           valid: np.ndarray, search: int = 14,
                           step_y: int = 1, min_mag_pct: float = 94.0,
                           uniq_win: int = 18, veg: np.ndarray | None = None,
                           veg_max: float = 0.45,
                           prior: np.ndarray | None = None,
                           prior_cap: int = 35, weight_scale: float = 0.9):
    """Per-row edge correspondences sourced from learned edge-probability maps
    (``ea_map`` for the RGB side, ``eb_map`` for the band reference side, both
    float [0,1]) instead of Sobel gradients. The candidate/uniqueness/parabola
    machinery mirrors :func:`edge_samples`; underlying Sobel signs are used
    only as a polarity veto (a learned map is unsigned, so without it a
    dark-to-bright edge could lock onto a nearby bright-to-dark one).

    Returns the same {row: (du, nan, w, x)} dict shape as edge_samples.
    """
    ga = cv2.Sobel(cv2.GaussianBlur(rgb_chan.astype(np.float32), (0, 0), 1.6),
                   cv2.CV_32F, 1, 0, ksize=3)
    gb = cv2.Sobel(cv2.GaussianBlur(ref_fixed.astype(np.float32), (0, 0), 1.6),
                   cv2.CV_32F, 1, 0, ksize=3)
    g_floor = 0.15 * np.percentile(np.abs(gb[valid]), min_mag_pct)
    min_mag = max(float(np.percentile(eb_map[valid], min_mag_pct)), 0.25)
    H, W = eb_map.shape
    out: dict = {}
    for y in range(8, H - 8, step_y):
        if not valid[y].any():
            continue
        row_b = eb_map[y]
        row_a = ea_map[y]
        prow, c1 = None, 0.0
        if prior is not None and y < prior.shape[0]:
            prow = prior[y] if prior.ndim == 2 else None
            c1 = prior[y] if prior.ndim == 1 else 0.0
        samples = []
        for xr in _row_peaks(row_b, min_mag, uniq_win):
            if xr < search + 2 or xr >= W - search - 2:
                continue
            c = 0
            if prior is not None:
                cv_ = prow[xr] if prow is not None else c1
                if np.isfinite(cv_) and abs(cv_) >= 5.0:
                    c = int(round(np.clip(cv_, -prior_cap, prior_cap)))
            if xr + c < search + 2 or xr + c >= W - search - 2:
                continue
            if not valid[y, xr - search:xr + search + 1].all():
                continue
            if veg is not None and veg[y, xr] > veg_max:
                continue
            lo, hi = xr + c - search, xr + c + search + 1
            seg = row_a[lo:hi]
            j = int(np.argmax(seg))
            if seg[j] < 0.5 * row_b[xr] or j in (0, len(seg) - 1):
                continue
            seg2 = seg.copy()
            seg2[max(0, j - 4):j + 5] = 0
            if seg2.max() > 0.75 * seg[j]:
                continue
            # polarity veto via the underlying signed gradients (only when
            # both carry real gradient signal at these positions)
            sa, sb = ga[y, lo + j], gb[y, xr]
            if sa * sb < 0 and min(abs(sa), abs(sb)) > g_floor:
                continue
            den = seg[j - 1] - 2 * seg[j] + seg[j + 1]
            sub = np.clip((seg[j - 1] - seg[j + 1]) / (2 * den), -1, 1) \
                if abs(den) > 1e-9 else 0.0
            du = (lo + j + sub) - xr
            w = min(row_b[xr] / (min_mag * 3), 1.0) * weight_scale
            samples.append((du, np.nan, w, float(xr)))
        if samples:
            out[float(y)] = np.array(samples)
    return out


def chain_detrend(samples: dict, min_len_rows: int = 120,
                  trend_cutoff_rows: float = 500.0, step_y: int = 2,
                  smooth_rows: float = 0.0, collect_chains: list | None = None):
    """Link edge samples into per-edge chains and remove each chain's own
    smooth offset (Gaussian low-pass along the chain).

    Each physical edge has a small systematic RED-vs-RGB localisation offset
    (spectral/blur differences). It is constant-to-slowly-varying along the
    edge, so subtracting the chain's own low-pass leaves the jello band while
    cancelling the cross-modal bias. Chains shorter than min_len_rows are
    dropped (their trend cannot be separated from signal).

    smooth_rows : optional per-chain low-pass (rows) applied to each residual
    via :func:`smooth_correction`, to suppress sub-pixel match noise before the
    residuals are pooled across edges. ``0`` (default) leaves the residuals raw
    - the safety smoothing is normally applied once, later, to the pooled
    per-row signal; use this only when residuals are consumed chain-by-chain.

    collect_chains : optional list. When provided, each kept chain's raw
    diagnostics are appended as a dict ``{ys, xs, du_raw, trend, resid, w}``
    (the residual BEFORE any ``smooth_rows`` step). This is purely observational
    - the returned samples are computed identically whether it is None or not -
    and exists so the QC report (:mod:`plumb.report`) can show the measured
    ``du``, the cross-modal ``trend`` removed, and the residual distributions.
    """
    from scipy.ndimage import gaussian_filter1d

    # flatten and sort samples by row
    rows_sorted = sorted(samples)
    chains: list = []          # each: dict(ys[], dus[], xs[], ws[])
    active: list = []          # (last_y, last_x, chain_idx)
    for y in rows_sorted:
        blk = samples[y]
        used = set()
        new_active = []
        for (last_y, last_x, ci) in active:
            if y - last_y > 6 * step_y:
                continue
            # nearest unused sample within 4 px
            best, bd = None, 4.0
            for si in range(len(blk)):
                if si in used:
                    continue
                d = abs(blk[si, 3] - last_x)
                if d < bd:
                    best, bd = si, d
            if best is None:
                new_active.append((last_y, last_x, ci))
                continue
            used.add(best)
            c = chains[ci]
            c["ys"].append(y); c["dus"].append(blk[best, 0])
            c["xs"].append(blk[best, 3]); c["ws"].append(blk[best, 2])
            new_active.append((y, blk[best, 3], ci))
        for si in range(len(blk)):
            if si not in used:
                chains.append(dict(ys=[y], dus=[blk[si, 0]],
                                   xs=[blk[si, 3]], ws=[blk[si, 2]]))
                new_active.append((y, blk[si, 3], len(chains) - 1))
        active = new_active

    out: dict = {}
    sigma = trend_cutoff_rows / 2.355 / step_y
    for c in chains:
        ys = np.array(c["ys"])
        if ys[-1] - ys[0] < min_len_rows:
            continue
        dus = np.array(c["dus"], float)
        trend = gaussian_filter1d(dus, max(sigma, 2.0), mode="nearest")
        resid = dus - trend
        if collect_chains is not None:
            collect_chains.append(dict(
                ys=ys.copy(), xs=np.array(c["xs"], float), du_raw=dus.copy(),
                trend=trend.copy(), resid=resid.copy(),
                w=np.array(c["ws"], float)))
        if smooth_rows and smooth_rows > 1e-3:
            resid = smooth_correction(resid, smooth_rows, mode="nearest")
        for y, du, w, x in zip(ys, resid, c["ws"], c["xs"]):
            out.setdefault(float(y), []).append((du, np.nan, w, x))
    return {y: np.array(v) for y, v in out.items()}


def fit_row_rotations_mixed(blocks: dict, f: float, pp,
                            agg_rows: int = 8, irls_c: float = 3.0):
    """Per-row 3-DOF rotation fit accepting du-only samples (dv=NaN).

    blocks: {row_y: array of (du, dv, weight, x_center)}; rows are pooled into
    agg_rows-tall bins to gather enough samples per fit.
    Returns dict(y, delta (N,3), resid (N,), n (N,)).
    """
    cx, cy = pp
    bins: dict = {}
    for y, blk in blocks.items():
        key = int(y // agg_rows) * agg_rows + agg_rows // 2
        bins.setdefault(key, []).append(
            np.column_stack([blk[:, 0], blk[:, 1], blk[:, 2], blk[:, 3],
                             np.full(len(blk), y)]))
    ys, deltas, resids, ns = [], [], [], []
    for key in sorted(bins):
        blk = np.vstack(bins[key])
        du, dv, w, xc, yrow = blk.T
        u = xc - cx
        v = yrow - cy
        rows_A, rows_b, rows_w = [], [], []
        for i in range(len(blk)):
            rows_A.append([u[i] * v[i] / f, -(f + u[i] ** 2 / f), v[i]])
            rows_b.append(du[i])
            rows_w.append(w[i])
            if np.isfinite(dv[i]):
                rows_A.append([f + v[i] ** 2 / f, -(u[i] * v[i] / f), -u[i]])
                rows_b.append(dv[i])
                rows_w.append(w[i])
        A = np.array(rows_A)
        bvec = np.array(rows_b)
        wvec = np.array(rows_w)
        if len(bvec) < 6:
            continue
        # ridge: du-only samples in a limited x-range cannot separate dX/dZ
        # from dY (near-collinear columns) - pull dX and dZ toward zero with
        # a pseudo-observation of ~lam px so dY (the pure row shift) absorbs
        # the common signal unless the data genuinely supports rotation terms.
        lam = 0.6 * np.sqrt(max(np.sum(np.asarray(rows_w)), 1.0))
        A_r = np.vstack([A,
                         [lam * f, 0.0, 0.0],
                         [0.0, 0.0, lam * 1500.0]])
        b_r = np.concatenate([bvec, [0.0, 0.0]])
        w0 = np.asarray(rows_w)
        for _ in range(2):
            w_r = np.concatenate([wvec, [1.0, 1.0]])
            Aw = A_r * w_r[:, None]
            coef, *_ = np.linalg.lstsq(Aw, b_r * w_r, rcond=None)
            r = bvec - A @ coef
            s = np.median(np.abs(r)) * 1.4826 + 0.3
            wvec = w0 / (1.0 + (r / (irls_c * s)) ** 2)
        ys.append(float(key))
        deltas.append(coef)
        resids.append(float(np.median(np.abs(r)) * 1.4826))
        ns.append(len(bvec))
    return dict(y=np.array(ys), delta=np.array(deltas),
                resid=np.array(resids), n=np.array(ns))

