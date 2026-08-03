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


def collect_band_samples(und, files, sift, mapx, mapy, veg, verbose=True,
                         chain_diag=None):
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
        cc = [] if chain_diag is not None else None
        ext = em.chain_detrend(em.edge_samples(und[:, :, chan], refb, vb,
                                               search=14, step_y=1, veg=veg,
                                               min_mag_pct=94.0),
                               min_len_rows=40, step_y=1, collect_chains=cc)
        if cc is not None:
            for d in cc:
                d["band"] = band
            chain_diag.extend(cc)
        ns = sum(len(v) for v in ext.values())
        if verbose:
            print(f"{band}: inl={inl_b} chains={ns}")
        for yy, blk in ext.items():
            smp[yy] = np.vstack([smp[yy], blk]) if yy in smp else blk
    if verbose:
        n_s = sum(len(v) for v in smp.values())
        print(f"pooled 4-band chain samples={n_s} rows={len(smp)}")
    return smp, (ref_red, valid_red, mono_red, H_red)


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
    Samples beyond 6 px of the row median are despiked first."""
    row_du = np.full(H0, np.nan)
    row_z = np.full((4, H0), np.nan)
    for yy, blk in smp.items():
        du = blk[:, 0]
        xs = blk[:, 3]
        med = np.median(du)
        keep = np.abs(du - med) < 6.0
        if keep.sum() < 1:
            continue
        row_du[int(yy)] = np.median(du[keep])
        for zi in range(4):
            mz = keep & (np.abs(xs - ZONE_CENTRES[zi]) < ZONE_COLLECT)
            if mz.sum() >= 1:
                row_z[zi, int(yy)] = np.median(du[mz])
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
                    report_dir: str | None = None, save_data: bool = True):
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
                                          verbose=verbose, chain_diag=chain_diag)
    smp = add_neighbor_ring_samples(smp, und, caps, num, sift, veg,
                                    verbose=verbose)
    row_du, row_z = aggregate_rows(smp)
    row_du = block_fallback(row_du, und, red_state[0], verbose=verbose)
    corrsig, sigs = build_correction(row_du, row_z, verbose=verbose)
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
                   chain_diag=chain_diag)
    return out
