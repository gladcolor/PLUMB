"""PLUMB — Per-Line Undistortion with Multispectral Bands.

End-to-end restoration of one Sequoia capture, organised in the stage order
of the paper (Section 4, Figure 6):

    0. undistort the rolling-shutter RGB (Brown-Conrady)
    1. build a global-shutter reference from each band
       (analytic fisheye->pinhole warp + SIFT residual homography,
        with anchor-chaining through RED when a band fails)
    2. vegetation mask (excess green)
    3. per-row edge-chain measurement, all bands pooled
    3b. neighbour-frame chains for the low-resolution corner ring
    4. robust per-row / per-zone aggregation + guarded block-NCC fallback
    5. safety-only conditioning (sigma=3 smoothing, coverage taper, slope cap; the 6 px despike happens in stage 4)
    6. single bicubic horizontal remap (per-zone triangular blend)
    7. JPEG output with spliced metadata, lens distortion tags zeroed

Every stage is an importable function so the notebooks can run and visualise
them one at a time; `restore_capture()` chains them exactly like the
production batch. No motion model is fitted anywhere — the per-row
measurement itself is the correction (the paper's "measure, don't model").
"""

from __future__ import annotations

import os
import re

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d as g1d
from scipy.ndimage import median_filter

from . import blocks as mw
from . import chains as em
from . import metadata
from .constants import (BLOCK_CORROBORATION_ROWS, BLOCK_CORROBORATION_TOL,
                        BLOCK_MAX_ABS_DX, MONO_A3, MONO_A5, MONO_CX, MONO_CY,
                        MONO_F, MONO_H, MONO_W, NEIGHBOR_WEIGHT,
                        RES_RATIO_MIN, RGB_DIST, RGB_FOCAL_PX, RGB_H,
                        RGB_PRINCIPAL_PX, RGB_W, ZONE_BLEND, ZONE_CENTRES,
                        ZONE_COLLECT)
from .dataset import index_captures

F, PP = RGB_FOCAL_PX, RGB_PRINCIPAL_PX
H0, W0 = RGB_H, RGB_W
K_RGB = np.array([[F, 0, PP[0]], [0, F, PP[1]], [0, 0, 1.0]])

BAND_CHANNELS = (("RED", 2), ("GRE", 1), ("REG", 2), ("NIR", 2))


# --------------------------------------------------------------------------
# Stage 0 — geometry
# --------------------------------------------------------------------------

def undistort_rgb(rgb: np.ndarray) -> np.ndarray:
    """Remove the RGB lens's Brown-Conrady distortion (Section 4.7: the
    output is delivered in this undistorted geometry, with the metadata
    distortion coefficients zeroed accordingly)."""
    return cv2.undistort(rgb, K_RGB, RGB_DIST)


def mono_pinhole_maps():
    """Analytic remap taking each fisheye mono band into the undistorted RGB
    pinhole geometry (up to a residual homography estimated per capture).
    Returns (mapx, mapy) of shape (RGB_H, RGB_W), sampling mono pixels."""
    us, vs = np.meshgrid(np.arange(W0, dtype=np.float64),
                         np.arange(H0, dtype=np.float64))
    x = (us - PP[0]) / F
    y = (vs - PP[1]) / F
    rad = np.sqrt(x * x + y * y)
    theta = np.arctan(rad)
    rf = MONO_F * (theta + MONO_A3 * theta ** 3 + MONO_A5 * theta ** 5)
    fac = np.where(rad > 1e-9, rf / (rad * F), MONO_F / F)
    mapx = (MONO_CX - x * F * fac).astype(np.float32)
    mapy = (MONO_CY - y * F * fac).astype(np.float32)
    return mapx, mapy


def reference_resolution_ratio(theta: np.ndarray) -> np.ndarray:
    """Mono-reference resolution per RGB pixel as a function of the field
    angle theta (paper Eq. 3): ~0.27 at the centre, collapsing towards the
    corners. Below RES_RATIO_MIN the reference cannot resolve edges."""
    return (MONO_F * (1 + 3 * MONO_A3 * theta ** 2 + 5 * MONO_A5 * theta ** 4)
            ) * (np.cos(theta) ** 2) / F


# --------------------------------------------------------------------------
# Stage 1 helpers — registration sanity guards
# --------------------------------------------------------------------------

def h_sane(H) -> bool:
    """Reject degenerate band homographies (corrugation-aliased SIFT can lock
    a wrong-but-consistent H). Healthy residual H moves interior points
    ~200 px median; degenerate ~1400 px. Interior grid only — the analytic
    model legitimately diverges at the corners."""
    if H is None:
        return False
    gx, gy = np.meshgrid(np.linspace(0.2, 0.8, 5) * W0,
                         np.linspace(0.2, 0.8, 5) * H0)
    grid = np.float32(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(-1, 1, 2)
    d = cv2.perspectiveTransform(grid, H) - grid
    return float(np.median(np.linalg.norm(d.reshape(-1, 2), axis=1))) < 600.0


def h_sane_nb(H) -> bool:
    """Neighbour-frame variant: inter-frame H legitimately shifts ~1000+ px
    (footprint displacement), so gate on displacement SPREAD instead —
    healthy neighbour H spread ~200–350 px, degenerate starburst >>800 px."""
    if H is None:
        return False
    gx, gy = np.meshgrid(np.linspace(0.2, 0.8, 5) * W0,
                         np.linspace(0.2, 0.8, 5) * H0)
    grid = np.float32(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(-1, 1, 2)
    d = cv2.perspectiveTransform(grid, H) - grid
    mag = np.linalg.norm(d.reshape(-1, 2), axis=1)
    return float(np.percentile(mag, 90) - np.percentile(mag, 10)) < 800.0


def loftr_rescue(gray_full, ref0_full):
    """Optional LoFTR registration fallback for a degenerate SIFT homography
    (validated on F7-0046: 1694 inliers where SIFT locked degenerate).
    Enabled with environment variable LOFTR_RESCUE=1; requires torch+kornia
    and a CUDA GPU. Returns (H, n_inliers) or None."""
    if os.environ.get("LOFTR_RESCUE") != "1":
        return None
    try:
        import torch
        from kornia.feature import LoFTR
        cl = cv2.createCLAHE(2.0, (16, 16))
        aa = cl.apply(cv2.resize(gray_full, (768, 576))).astype(np.float32) / 255
        bb = cl.apply(cv2.resize(ref0_full, (768, 576))).astype(np.float32) / 255
        m = LoFTR(pretrained="outdoor").to("cuda").eval()
        with torch.inference_mode():
            o = m({"image0": torch.from_numpy(aa)[None, None].cuda(),
                   "image1": torch.from_numpy(bb)[None, None].cuda()})
        k0 = o["keypoints0"].cpu().numpy()
        k1 = o["keypoints1"].cpu().numpy()
        cf = o["confidence"].cpu().numpy()
        del m, o
        torch.cuda.empty_cache()
        sel = cf > 0.3
        if sel.sum() < 12:
            return None
        sx, sy = W0 / 768.0, H0 / 576.0
        Hn, mk = cv2.findHomography(k1[sel] * [sx, sy], k0[sel] * [sx, sy],
                                    cv2.RANSAC, 8.0)
        if Hn is not None and mk.sum() >= 10 and h_sane(Hn):
            return Hn, int(mk.sum())
    except Exception as e:  # any failure falls back to band-skip
        print("LoFTR rescue failed:", e)
    return None


# --------------------------------------------------------------------------
# Stage 2 — vegetation mask
# --------------------------------------------------------------------------

def vegetation_mask(und: np.ndarray) -> np.ndarray:
    """Smoothed excess-green fraction map. Vegetation sways in the wind
    during the ~77 ms between the mono and RGB exposures, so edges in canopy
    measure the wind, not the rolling shutter — they are excluded."""
    f32 = und.astype(np.int16)
    exg = 2 * f32[:, :, 1] - f32[:, :, 2] - f32[:, :, 0]
    return cv2.blur((exg > max(20, np.percentile(exg, 60))).astype(np.float32),
                    (31, 31))


# --------------------------------------------------------------------------
# Stages 1+3 — per-band reference building and edge-chain measurement
# --------------------------------------------------------------------------

def normalize_mono(m16: np.ndarray) -> np.ndarray:
    """Percentile-stretch a 16-bit mono TIF to uint8 for matching."""
    lo, hi = np.percentile(m16, (1, 99.5))
    return (np.clip((m16.astype(np.float32) - lo) / max(hi - lo, 1), 0, 1)
            * 255).astype(np.uint8)


def _tag(blk, src):
    """Normalize a sample block to 5 columns (du, dv, w, x, source-id) so
    blocks from different evidence sources can be vstacked and aggregation
    can vote per source. src 0 = Sobel-class (chains/prior/neighbour)."""
    if blk.shape[1] >= 5:
        return blk
    return np.hstack([blk, np.full((len(blk), 1), float(src), blk.dtype)])


def collect_band_samples(und, files, sift, mapx, mapy, veg, verbose=True,
                         chain_diag=None, use_prior=True):
    """Stages 1 and 3 for all four bands: build each band's reference in RGB
    geometry (analytic warp + SIFT residual homography; anchor-chaining via
    RED when direct registration fails) and extract detrended edge chains.

    Returns (samples, red_state) where samples is {row: (du, dv, w, x)} arrays
    pooled over bands, and red_state = (ref_red, valid_red, mono_red, H_red)
    for the block fallback and the notebooks.

    chain_diag : optional list; when provided, every measured edge chain's raw
    diagnostics (du/trend/residual, tagged with its band) are appended for the
    QC report. Observational only - the returned samples are unchanged.
    """
    smp: dict = {}
    ref_red = valid_red = mono_red = H_red = None
    prior = prior_aux = None
    edge_src = os.environ.get("PLUMB_EDGE", "")
    edge_names = [s for s in re.split(r"[+,]", edge_src) if s]
    use_teed = bool(edge_names)    # one or more sources: "teed", "teed+muge", ...
    ea_maps = {}           # per-source edge map of the RGB frame, on demand
    for band, chan in BAND_CHANNELS:
        if band not in files:
            continue
        m16 = cv2.imread(files[band], cv2.IMREAD_UNCHANGED)
        if m16 is None:
            continue
        mono = normalize_mono(m16)
        ref0 = cv2.remap(mono, mapx, mapy, cv2.INTER_CUBIC)
        val0 = (cv2.remap(np.full_like(mono, 255), mapx, mapy,
                          cv2.INTER_NEAREST) > 128)
        k1, d1 = sift.detectAndCompute(cv2.resize(ref0, None, fx=0.5, fy=0.5), None)
        k2, d2 = sift.detectAndCompute(cv2.resize(und[:, :, chan], None,
                                                  fx=0.5, fy=0.5), None)
        mts = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
        good = [g for g, b in mts if g.distance < 0.82 * b.distance]
        Hb = None
        inl_b = 0
        if len(good) >= 40:
            p1 = np.float32([k1[t.queryIdx].pt for t in good]) * 2
            p2 = np.float32([k2[t.trainIdx].pt for t in good]) * 2
            Hb, mkb = cv2.findHomography(p1, p2, cv2.RANSAC, 4.0)
            if Hb is not None and mkb.sum() < 25:
                Hb = None
            if Hb is not None:
                inl_b = int(mkb.sum())
        if Hb is not None and not h_sane(Hb):
            if verbose:
                print(f"{band}: DEGENERATE homography rejected ({inl_b} inl)")
            Hb = None
        if Hb is None and band == "RED":
            res = loftr_rescue(cv2.cvtColor(und, cv2.COLOR_BGR2GRAY), ref0)
            if res is not None:
                Hb, inl_b = res
                if verbose:
                    print(f"RED: LoFTR rescue registration ({inl_b} inl)")
        if Hb is None and mono_red is not None and H_red is not None:
            # ANCHOR CHAINING: band -> RED mono-to-mono, then inherit RED's
            # calibrated chain to RGB (rescues NIR, whose spectral gap defeats
            # direct SIFT matching against the RGB channels).
            ka, da = sift.detectAndCompute(mono, None)
            kb2, db2 = sift.detectAndCompute(mono_red, None)
            mts2 = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db2, k=2)
            good2 = [g for g, b in mts2 if g.distance < 0.82 * b.distance]
            if len(good2) >= 30:
                q1 = np.float32([ka[t.queryIdx].pt for t in good2])
                q2 = np.float32([kb2[t.trainIdx].pt for t in good2])
                Hm, mkm = cv2.findHomography(q1, q2, cv2.RANSAC, 3.0)
                if Hm is not None and mkm.sum() >= 20:
                    mono_c = cv2.warpPerspective(mono, Hm, (MONO_W, MONO_H))
                    ref0 = cv2.remap(mono_c, mapx, mapy, cv2.INTER_CUBIC)
                    vmask = cv2.warpPerspective(np.full_like(mono, 255), Hm,
                                                (MONO_W, MONO_H))
                    val0 = (cv2.remap(vmask, mapx, mapy, cv2.INTER_NEAREST) > 128)
                    Hb = H_red
                    if verbose:
                        print(f"{band}: anchor-chained via RED "
                              f"(m2m inl={int(mkm.sum())})")
        if Hb is None:
            if verbose:
                print(band, "skip: no registration")
            continue
        refb = cv2.warpPerspective(ref0, Hb, (W0, H0))
        vb = cv2.warpPerspective(val0.astype(np.uint8) * 255, Hb, (W0, H0)) > 128
        if band == "RED":
            ref_red, valid_red = refb, vb
            mono_red = mono
            H_red = Hb
            # predict-then-verify: coarse wide-window per-row prior measured
            # against the RED reference re-centres every band's edge search
            if use_prior:
                prior, prior_aux = row_prior(und, ref_red, valid_red, veg=veg,
                                             verbose=verbose)
        cc = [] if chain_diag is not None else None
        ext = em.chain_detrend(em.edge_samples(und[:, :, chan], refb, vb,
                                               search=14, step_y=1, veg=veg,
                                               min_mag_pct=float(os.environ.get(chr(80)+chr(76)+chr(85)+chr(77)+chr(66)+chr(95)+chr(77)+chr(73)+chr(78)+chr(77)+chr(65)+chr(71), 94.0)), prior=prior),
                               min_len_rows=40, step_y=1, collect_chains=cc)
        if cc is not None:
            for d in cc:
                d["band"] = band
            chain_diag.extend(cc)
        ns = sum(len(v) for v in ext.values())
        if verbose:
            print(f"{band}: inl={inl_b} chains={ns}")
        for yy, blk in ext.items():
            blk = _tag(blk, 0)
            smp[yy] = np.vstack([smp[yy], blk]) if yy in smp else blk
        if use_teed:
            # learned-edge evidence sources, each chain-linked separately so
            # near-duplicate peaks cannot zigzag one tracker, then pooled with
            # a per-source id so aggregation can give each source ONE vote
            # (sample-count imbalance must not let one source dominate)
            from . import learned_edges
            for si, sname in enumerate(edge_names, start=1):
                if sname not in ea_maps:
                    ea_maps[sname] = learned_edges.edge_map(und, mode=sname)
                eb_map = learned_edges.edge_map(refb.astype(np.uint8), mode=sname)
                ext2 = em.chain_detrend(
                    em.edge_samples_from_maps(und[:, :, chan], refb,
                                              ea_maps[sname], eb_map, vb,
                                              search=14, step_y=1,
                                              veg=veg, prior=prior),
                    min_len_rows=40, step_y=1)
                if ext2:
                    ns2 = sum(len(v) for v in ext2.values())
                    if verbose:
                        print(f"{band}: +{sname.upper()} chains={ns2}")
                    for yy, blk in ext2.items():
                        blk = _tag(blk, si)
                        smp[yy] = np.vstack([smp[yy], blk]) if yy in smp else blk
    if verbose:
        n_s = sum(len(v) for v in smp.values())
        print(f"pooled 4-band chain samples={n_s} rows={len(smp)}")
    return smp, (ref_red, valid_red, mono_red, H_red, prior, prior_aux)


def whittaker(y, w, lam):
    """Weighted Whittaker smoother (2nd-difference penalty, banded solve).

    Sharp low-pass in period space: at lam=1500 a 20-row oscillation keeps
    ~6 %, 30 rows ~26 %, while the physical jello band (81-175 rows at this
    readout; gyro band 120-260 Hz) keeps 95-98 %. Used as the band-limit
    guard: vibration is a smooth mechanical resonance, so any sub-~50-row
    structure in a measured signal is estimation noise by construction.
    """
    from scipy.sparse import eye as speye, diags
    from scipy.sparse.linalg import spsolve
    n = len(y)
    W = diags(w)
    D = diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n))
    A = W + lam * (D.T @ D)
    return spsolve(A.tocsc(), W @ y)


# --------------------------------------------------------------------------
# Stage 2b — predict-then-verify row prior (dense row cross-correlation)
# --------------------------------------------------------------------------

def row_prior(und, ref_fixed, valid, veg=None, search=35, nwin=12, win_w=384,
              min_agree=2, verbose=True):
    """Coarse per-row/per-column du prediction from dense gradient-profile
    correlation (predict-then-verify stage 1).

    The +-14 px edge-search window truncates excursions beyond it, and the
    per-row medians then shrink toward zero (survivorship).  This stage
    measures a coarse wide-window (+-``search`` px) per-row shift in ``nwin``
    independent column windows, keeps only values corroborated by NEIGHBOURING
    windows (local coherence: jello varies smoothly with column, while
    corrugation cycle-slips and moving objects are window-local), interpolates
    the agreeing windows across the frame width, and returns a (H, W) float32
    prior FIELD (NaN where unknown) used only to RE-CENTRE the tight
    edge-match window.  The prior never reaches the image directly - every
    value in the correction is still an accepted, guarded edge match.
    """
    g = cv2.cvtColor(und, cv2.COLOR_BGR2GRAY).astype(np.float32)
    ga = np.abs(cv2.Sobel(cv2.GaussianBlur(g, (0, 0), 1.6), cv2.CV_32F, 1, 0, 3))
    gb = np.abs(cv2.Sobel(cv2.GaussianBlur(ref_fixed.astype(np.float32),
                                           (0, 0), 1.6), cv2.CV_32F, 1, 0, 3))
    gb *= valid
    if veg is not None:
        # same philosophy as the chain-side per-sample gate: vegetation moves
        # between the band and RGB exposures (wind), so it must contribute
        # NOTHING to the correlation. Masking the gradients (rather than
        # gating on window-mean vegetation) removes it at the source - a
        # window that is 40 % canopy otherwise passes a mean-gate while its
        # correlation is still vegetation-dominated (0010 stream-channel
        # fabrication, 2026-07-17).
        keep = (veg <= 0.45).astype(np.float32)
        ga = ga * keep
        gb = gb * keep
    Hh, Ww = ga.shape
    rows_i = np.arange(Hh)

    sig = np.full((nwin, Hh), np.nan, np.float32)
    centers = np.zeros(nwin, np.float32)
    for wi in range(nwin):
        x0 = int((Ww - win_w) * wi / max(nwin - 1, 1))
        x0 = max(search + 2, min(Ww - win_w - search - 2, x0))
        centers[wi] = x0 + win_w / 2
        A = ga[:, x0:x0 + win_w].copy()
        A -= A.mean(axis=1, keepdims=True)
        na = np.linalg.norm(A, axis=1) + 1e-6
        ok = (valid[:, x0:x0 + win_w].mean(axis=1) > 0.92) & \
             (na > np.percentile(na, 30))
        if ok.sum() < 50:
            continue
        scores = np.full((2 * search + 1, Hh), -2, np.float32)
        for k, s in enumerate(range(-search, search + 1)):
            B = gb[:, x0 + s:x0 + s + win_w]
            B = B - B.mean(axis=1, keepdims=True)
            nb = np.linalg.norm(B, axis=1) + 1e-6
            scores[k] = (A * B).sum(axis=1) / (na * nb)
        kb = scores.argmax(axis=0)
        top = scores[kb, rows_i]
        km = np.clip(kb, 1, 2 * search - 1)
        s_m, s_p = scores[km - 1, rows_i], scores[km + 1, rows_i]
        den = s_m - 2 * scores[km, rows_i] + s_p
        with np.errstate(invalid="ignore", divide="ignore"):
            sub = np.where(np.abs(den) > 1e-9,
                           np.clip((s_m - s_p) / (2 * den), -1, 1), 0.0)
        du = -(kb - search + sub)          # ref shifted +s matches -> RGB is -s
        good = ok & (top > 0.25) & (kb > 0) & (kb < 2 * search)
        col = np.where(good, du, np.nan).astype(np.float32)
        fin = np.isfinite(col)
        if fin.sum() > 30:
            f = col.copy()          # cycle-slip despike on gap-filled copy
            f[~fin] = np.interp(np.flatnonzero(~fin), np.flatnonzero(fin),
                                col[fin])
            f = median_filter(f, 13)
            # BAND-LIMIT the prior hard: on blur-streaked repetitive texture
            # the wide-window correlation hops ribs row-to-row; those 15-45
            # row oscillations are physically impossible (resonance band is
            # 81-175 rows) and, if left in, the recentred windows make the
            # chains "verify" them (F5-0060/0098 sawtooth, 2026-07-18)
            f = whittaker(f, np.where(fin, 1.0, 0.05), 8000.0)
            keep = fin.copy()       # bridge short gaps only (<=40 rows)
            gap = np.flatnonzero(~fin)
            if gap.size:
                for r in np.split(gap, np.flatnonzero(np.diff(gap) > 1) + 1):
                    if len(r) <= 40:
                        keep[r] = True
            sig[wi] = np.where(keep, f, np.nan)

    # LOCAL coherence: a window's value stands only if a neighbouring window
    # (within +-2 positions) tells a compatible story on that row
    agree = np.zeros((nwin, Hh), bool)
    with np.errstate(invalid="ignore"):
        for wi in range(nwin):
            nb_idx = [w for w in range(max(0, wi - 2), min(nwin, wi + 3))
                      if w != wi]
            local = np.nanmedian(sig[nb_idx], axis=0)
            tol = np.maximum(4.0, 0.25 * np.abs(local))
            agree[wi] = np.isfinite(sig[wi]) & np.isfinite(local) & \
                (np.abs(sig[wi] - local) <= tol)
    n_ag = agree.sum(axis=0)

    field = np.full((Hh, Ww), np.nan, np.float32)
    xw = np.arange(Ww, dtype=np.float32)
    for y in np.flatnonzero(n_ag >= min_agree):
        m = agree[:, y]
        field[y] = np.interp(xw, centers[m], sig[m, y])
    if verbose:
        fr = np.isfinite(field[:, Ww // 2])
        amp = np.nanstd(field[fr, Ww // 2]) if fr.any() else 0.0
        print(f"row-prior: rows={int(fr.sum())}/{Hh} amp={amp:.2f}px "
              f"max|p|={np.nanmax(np.abs(field[np.isfinite(field)])) if np.isfinite(field).any() else 0:.1f}")
    aux = dict(sig=sig, centers=centers, agree=agree, n_ag=n_ag)
    return field, aux


def add_prior_gap_rows(smp, prior_aux, min_agree=3, weight=0.35, verbose=True):
    """Admit the coherence-verified xcorr measurement as evidence ONLY on rows
    where the edge chains produced nothing (the v10 rule: gap-fill never
    dilutes rows that have their own evidence). Each agreeing column window
    contributes one x-resolved sample, so the zone blend gets real column
    structure on these rows too."""
    if prior_aux is None:
        return smp
    sig, centers = prior_aux["sig"], prior_aux["centers"]
    agree, n_ag = prior_aux["agree"], prior_aux["n_ag"]
    n_add = 0
    for y in np.flatnonzero(n_ag >= min_agree):
        yy = float(y)
        if yy in smp:                      # row already measured by chains
            continue
        rows = [(float(sig[wi, y]), np.nan, weight, float(centers[wi]), 0.0)
                for wi in np.flatnonzero(agree[:, y])]
        if rows:
            smp[yy] = np.array(rows, np.float64)
            n_add += 1
    if verbose:
        print(f"prior gap-fill: +{n_add} rows (>= {min_agree} windows agreeing)")
    return smp


# --------------------------------------------------------------------------
# Stage 3b — neighbour-frame corner patch
# --------------------------------------------------------------------------

def add_neighbor_ring_samples(smp, und, caps, num, sift, veg, verbose=True):
    """The fisheye low-resolution ring (res_ratio < RES_RATIO_MIN) cannot be
    measured from any band; a registered neighbouring capture's sharp centre
    sees this capture's corners. Chains from the neighbour are admitted on
    the ring only, at reduced weight."""
    th_grid = np.linspace(0, 0.75, 400)
    rr = reference_resolution_ratio(th_grid)
    th0 = th_grid[np.argmax(rr < RES_RATIO_MIN)] if (rr < RES_RATIO_MIN).any() else None
    if not th0 or th0 <= 0:
        return smp
    r0_px = np.tan(th0) * F
    for nb in (num + 1, num - 1):
        fn = caps.get(nb)
        if not fn or "RGB" not in fn:
            continue
        rgb_n = cv2.imread(fn["RGB"],
                           cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
        if rgb_n is None:          # corrupt / zero-byte neighbour file
            continue
        und_n = undistort_rgb(rgb_n)
        g_i = cv2.cvtColor(und, cv2.COLOR_BGR2GRAY)
        g_n = cv2.cvtColor(und_n, cv2.COLOR_BGR2GRAY)
        kA, dA = sift.detectAndCompute(cv2.resize(g_n, None, fx=0.5, fy=0.5), None)
        kB, dB = sift.detectAndCompute(cv2.resize(g_i, None, fx=0.5, fy=0.5), None)
        mtsN = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dA, dB, k=2)
        goodN = [g for g, b in mtsN if g.distance < 0.8 * b.distance]
        if len(goodN) < 30:
            if verbose:
                print(f"neighbor {nb}: few matches {len(goodN)}")
            continue
        q1 = np.float32([kA[t.queryIdx].pt for t in goodN]) * 2
        q2 = np.float32([kB[t.trainIdx].pt for t in goodN]) * 2
        Hn, mkN = cv2.findHomography(q1, q2, cv2.RANSAC, 5.0)
        if Hn is None or mkN.sum() < 20 or not h_sane_nb(Hn):
            if verbose:
                print(f"neighbor {nb}: homography weak/degenerate "
                      f"({len(goodN)} matches, "
                      f"{0 if Hn is None else int(mkN.sum())} inl)")
            continue
        inl_n = int(mkN.sum())
        ref_n = cv2.warpPerspective(g_n, Hn, (W0, H0))
        val_n = cv2.warpPerspective(np.full((H0, W0), 255, np.uint8),
                                    Hn, (W0, H0)) > 128
        ext = em.chain_detrend(em.edge_samples(g_i, ref_n, val_n, search=14,
                                               step_y=1, veg=veg,
                                               min_mag_pct=94.0),
                               min_len_rows=40, step_y=1)
        added = 0
        for yy, blk in ext.items():
            ring = ((blk[:, 3] - PP[0]) ** 2 + (yy - PP[1]) ** 2) > r0_px * r0_px
            if not ring.any():
                continue
            sub = blk[ring].copy()
            sub[:, 2] = np.minimum(sub[:, 2], NEIGHBOR_WEIGHT)
            sub = _tag(sub, 0)
            smp[yy] = np.vstack([smp[yy], sub]) if yy in smp else sub
            added += int(ring.sum())
        if verbose:
            print(f"neighbor {nb}: inl={inl_n} ring-chains added={added} "
                  f"(r0={r0_px:.0f}px)")
        if added > 500:
            break
    return smp


# --------------------------------------------------------------------------
# Stage 4 — robust aggregation + guarded block fallback
# --------------------------------------------------------------------------

def aggregate_rows(smp):
    """Per-row robust medians, globally and in the four horizontal zones.
    Samples beyond 6 px of the row median are despiked first.

    Multi-source rows use an EQUAL-VOTE ensemble: each evidence source
    (Sobel-class 0, learned maps 1..n) is reduced to its own median first,
    then the row value is the median across sources. A learned map that
    contributes 20x more samples (MuGE) therefore cannot outvote the other
    sources on rows where they disagree - this is the guard that lets
    corrugation-rib aliasing in one source be overruled by the others."""
    row_du = np.full(H0, np.nan)
    row_z = np.full((4, H0), np.nan)
    for yy, blk in smp.items():
        du = blk[:, 0]
        xs = blk[:, 3]
        src = blk[:, 4] if blk.shape[1] > 4 else np.zeros(len(blk))
        med = np.median(du)
        keep = np.abs(du - med) < 6.0
        if keep.sum() < 1:
            continue
        srcs = np.unique(src[keep])
        row_du[int(yy)] = np.median([np.median(du[keep & (src == s)])
                                     for s in srcs])
        for zi in range(4):
            mz = keep & (np.abs(xs - ZONE_CENTRES[zi]) < ZONE_COLLECT)
            if mz.sum() >= 1:
                zs = np.unique(src[mz])
                row_z[zi, int(yy)] = np.median([np.median(du[mz & (src == s)])
                                                for s in zs])
    return row_du, row_z


def block_fallback(row_du, und, ref_red, verbose=True):
    """Fill chain-free rows with coarse block-NCC evidence — then GUARD it.

    A block-only row is a single coarse measurement standing alone in an
    otherwise evidence-free span; one bad value (+20 px) once seeded a
    fabricated full-width oscillation via interpolation (F6-0077 case study).
    Guards: |dx| <= BLOCK_MAX_ABS_DX, and corroboration by another evidence
    row within +-BLOCK_CORROBORATION_ROWS agreeing to BLOCK_CORROBORATION_TOL.
    """
    if ref_red is None:
        return row_du
    mb = mw.measure(und, cv2.resize(ref_red, (MONO_W, MONO_H),
                                    interpolation=cv2.INTER_AREA),
                    None, band_channel=2, block_h=24, block_w=256, step_y=8,
                    step_x=64, min_score=0.30, H_full=np.diag([3.6, 3.6, 1.0]))
    n_fill = 0
    filled = []
    for i, yb in enumerate(mb["y"]):
        yi = int(yb)
        lo_, hi_ = max(0, yi - 16), min(H0, yi + 17)
        if np.isnan(row_du[lo_:hi_]).all() and mb["mad"][i] < 5.0:
            row_du[yi] = mb["dx"][i]
            filled.append(yi)
            n_fill += 1
    n_drop = 0
    for yi in filled:
        v = float(row_du[yi])
        near = [float(row_du[r])
                for r in range(max(0, yi - BLOCK_CORROBORATION_ROWS),
                               min(H0, yi + BLOCK_CORROBORATION_ROWS + 1))
                if r != yi and np.isfinite(row_du[r])]
        if (abs(v) > BLOCK_MAX_ABS_DX or
                not any(abs(v - w) <= BLOCK_CORROBORATION_TOL for w in near)):
            row_du[yi] = np.nan
            n_drop += 1
    if verbose:
        print(f"block-fallback rows filled: {n_fill - n_drop} "
              f"(dropped {n_drop}: |dx|>{BLOCK_MAX_ABS_DX:.0f} or uncorroborated)")
    return row_du


# --------------------------------------------------------------------------
# Stage 5 — safety-only conditioning
# --------------------------------------------------------------------------

def dense_sig(rd, fallback):
    """Densify one zone's sparse per-row signal for application.

    Interpolate across gaps, smooth (chains.smooth_correction, sigma=3 rows —
    measurement noise only; the jello period is 91-135 rows), taper to zero away
    from evidence (~40 rows), and bound the row-to-row slope at +-0.9 px/row
    (tear-proof). Rows with no usable evidence anywhere get zero correction, not
    a crash.
    """
    rd2 = np.where(np.isfinite(rd), rd, fallback)
    hv = np.flatnonzero(np.isfinite(rd2))
    if len(hv) < 10:
        return np.zeros(H0)
    dn = np.interp(np.arange(H0), hv, rd2[hv])
    dn = em.smooth_correction(dn)          # sigma=3-row safety low-pass (de-aliases)
    # band-limit to the physically possible resonance band (Whittaker, v11):
    # measured rows carry full weight, interpolated rows little, so genuine
    # 81-175-row jello passes ~95-98 % while sub-50-row estimation noise
    # (rib-hopping, blur streaks) is suppressed
    wme = np.full(H0, 0.08)
    wme[hv] = 1.0
    dn = whittaker(dn, wme, 1500.0)
    ix = np.clip(np.searchsorted(hv, np.arange(H0)), 1, len(hv) - 1)
    ds = np.minimum(np.abs(np.arange(H0) - hv[ix - 1]),
                    np.abs(hv[ix] - np.arange(H0)))
    ww = g1d(np.clip(1.2 - ds / 40.0, 0, 1), 10.0)
    s_ = dn * ww
    s2 = np.clip(np.diff(s_), -0.9, 0.9)
    return np.concatenate([[s_[0]], s_[0] + np.cumsum(s2)])


# --------------------------------------------------------------------------
# Stage 6 — zone blend and single remap
# --------------------------------------------------------------------------

def build_correction(row_du, row_z, verbose=True):
    """Blend the four conditioned zone signals across x with triangular
    weights -> dense dx(row, col) correction field."""
    have = np.flatnonzero(np.isfinite(row_du))
    sigs = [dense_sig(row_z[zi], row_du) for zi in range(4)]
    if verbose:
        zcov = [int(np.isfinite(row_z[zi]).sum()) for zi in range(4)]
        span = f"{have.min()}-{have.max()}" if len(have) else "NONE (zero correction)"
        amps = [round(float(np.std(s)), 2) for s in sigs]
        print(f"coverage rows={len(have)} span {span} zone rows={zcov} amps={amps}")
    xw = np.arange(W0, dtype=np.float32)
    corrsig = np.zeros((H0, W0), np.float32)
    wsum = np.zeros(W0, np.float32)
    for zi in range(4):
        wz = np.clip(1.0 - np.abs(xw - ZONE_CENTRES[zi]) / ZONE_BLEND, 0, 1)
        corrsig += sigs[zi].astype(np.float32)[:, None] * wz[None, :]
        wsum += wz
    corrsig /= np.maximum(wsum, 1e-6)[None, :]
    return corrsig, sigs


def apply_correction(und, corrsig):
    """One bicubic horizontal remap (the only resampling of image content)."""
    mxm, mym = np.meshgrid(np.arange(W0, dtype=np.float32),
                           np.arange(H0, dtype=np.float32))
    return cv2.remap(und, mxm + corrsig, mym, cv2.INTER_CUBIC,
                     borderMode=cv2.BORDER_REPLICATE)


# --------------------------------------------------------------------------
# Stage 7 — output with metadata
# --------------------------------------------------------------------------

def write_output(out_jpg, corr, src_rgb_path):
    """JPEG with the source capture's EXIF/GPS/XMP spliced in, then the XMP
    PerspectiveDistortion coefficients zeroed in place — the delivered image
    is in undistorted geometry, so downstream photogrammetry must not
    re-apply the lens model (Section 4.7)."""
    metadata.imwrite_with_meta(out_jpg, corr, src_rgb_path, quality=95)
    buf = open(out_jpg, "rb").read()
    m = re.search(rb'(Camera:PerspectiveDistortion=")([^"]+)(")', buf)
    if m and len(m.group(2)) >= 9:
        new = b"0,0,0,0,0" + b" " * (len(m.group(2)) - 9)
        with open(out_jpg, "wb") as f:
            f.write(buf[:m.start(2)] + new + buf[m.end(2):])


# --------------------------------------------------------------------------
# End-to-end
# --------------------------------------------------------------------------

def restore_capture(flight_dir: str, num: int, out_jpg: str | None = None,
                    verbose: bool = True, return_debug: bool = False,
                    report_dir: str | None = None, save_data: bool = True,
                    passes: int = 2, gap_fill: bool = True, use_prior: bool = True):
    """Restore one capture's RGB image. Mirrors the production batch exactly.

    Parameters
    ----------
    flight_dir : folder containing the capture's IMG_*_RGB.JPG + band TIFs
                 (neighbouring captures, if present, improve the corners)
    num        : capture number (the 4-digit field in the filename)
    out_jpg    : if given, write the restored JPEG (with metadata) there
    return_debug : also return every intermediate for inspection/notebooks
    report_dir : if given, write a self-contained QC report (HTML + PNG figures
                 + JSON + CSV) of this correction there - the row-wise measured
                 displacement and its trend/residual, the applied correction and
                 its distribution, the recorded airframe vibration and its
                 spectrum, coverage, and an interactive before/after viewer. See
                 :func:`plumb.report.build_report`.
    save_data  : when a report is written, also save every intermediate array to
                 ``intermediates.npz`` (default True). Ignored without report_dir.

    Returns a dict with the corrected image and, with return_debug, all
    intermediates: und, veg, samples, red reference, row_du, row_z, sigs,
    corrsig.
    """
    caps = index_captures(flight_dir)
    files = caps[num]
    rgb = cv2.imread(files["RGB"],
                     cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
    und = undistort_rgb(rgb)
    mapx, mapy = mono_pinhole_maps()
    sift = cv2.SIFT_create(nfeatures=14000, contrastThreshold=0.02)
    veg = vegetation_mask(und)

    chain_diag = [] if (return_debug or report_dir) else None
    smp, red_state = collect_band_samples(und, files, sift, mapx, mapy, veg,
                                          verbose=verbose, chain_diag=chain_diag,
                                          use_prior=use_prior)
    smp = add_neighbor_ring_samples(smp, und, caps, num, sift, veg,
                                    verbose=verbose)
    if gap_fill:
        # off by default: on vegetation-dominated rows the wide-window signal
        # can encode wind motion, and rows without chain evidence should taper
        # rather than trust it (0010 stream-channel fabrication, 2026-07-17)
        smp = add_prior_gap_rows(smp, red_state[5], verbose=verbose)
    row_du, row_z = aggregate_rows(smp)
    row_du = block_fallback(row_du, und, red_state[0], verbose=verbose)
    corrsig, sigs = build_correction(row_du, row_z, verbose=verbose)
    corr = apply_correction(und, corrsig)

    for _extra in range(passes - 1):
     if True:
        # SECOND PASS (v10 recipe): the residual after pass 1 is small enough
        # for the plain +-14 px window; re-measure the corrected image against
        # freshly registered band references and COMPOSE the two corrections,
        # so the delivered image is still a single resample of `und`.
        if verbose:
            print("-- second pass --")
        # pass 2 runs WITHOUT the prior: the residual is small enough for the
        # plain +-14 px window, and re-deriving a prior from the once-warped
        # image only re-imports texture-phase noise. Its correction is also
        # clipped - a residual pass has no business moving anything far.
        smp2, red2 = collect_band_samples(corr, files, sift, mapx, mapy,
                                          vegetation_mask(corr),
                                          verbose=verbose, use_prior=False)
        row_du2, row_z2 = aggregate_rows(smp2)
        row_du2 = block_fallback(row_du2, corr, red2[0], verbose=verbose)
        corrsig2, sigs2 = build_correction(row_du2, row_z2, verbose=verbose)
        corrsig = corrsig + np.clip(corrsig2, -8.0, 8.0)
        corr = apply_correction(und, corrsig)

    if out_jpg:
        write_output(out_jpg, corr, files["RGB"])
        if verbose:
            print("OUT", out_jpg)

    if report_dir:
        from . import report as _report
        debug = dict(flight_dir=flight_dir, num=num, files=files, und=und,
                     corrected=corr, veg=veg, samples=smp, chain_diag=chain_diag,
                     row_du=row_du, row_z=row_z, sigs=sigs, corrsig=corrsig)
        path = _report.build_report(report_dir, debug, verbose=verbose,
                                    save_data=save_data)
        if verbose:
            print("REPORT", path)

    out = {"corrected": corr, "files": files}
    if return_debug:
        out.update(und=und, veg=veg, samples=smp, red_state=red_state,
                   row_du=row_du, row_z=row_z, sigs=sigs, corrsig=corrsig,
                   chain_diag=chain_diag, prior=red_state[4])
    return out
