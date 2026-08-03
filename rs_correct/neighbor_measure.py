"""Same-modality block matching between OVERLAPPING neighbor RGB captures.

Both frames are wavy, so each match constrains the DIFFERENCE of the two
frames' trajectories at the matched rows:

    d_i - [flow(u_i, v_i) delta_i(y_i) - flow(u_j, v_j) delta_j(y_j)]
        - parallax(x_i, y_i)  ~ 0

Compared with matching against the mono bands this is sharp-to-sharp and
spectrally identical (noise ~0.3-1 px instead of 1-8 px), at the cost of a
smooth per-pair parallax nuisance (the 12-35 m baseline makes roofs shift by
tens of px relative to the ground plane).
"""

from __future__ import annotations

import cv2
import numpy as np


def _prep(gray: np.ndarray) -> np.ndarray:
    f = gray.astype(np.float32)
    lo = cv2.GaussianBlur(f, (0, 0), 12)
    hp = f - lo
    s = cv2.GaussianBlur(hp * hp, (0, 0), 12) ** 0.5 + 1.0
    return hp / s


def register_pair(gray_i: np.ndarray, gray_j: np.ndarray, scale: float = 0.25):
    """Homography j -> i estimated at reduced scale (same modality)."""
    a = cv2.resize(gray_i, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    b = cv2.resize(gray_j, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sift = cv2.SIFT_create(nfeatures=4000)
    k1, d1 = sift.detectAndCompute(b, None)
    k2, d2 = sift.detectAndCompute(a, None)
    if d1 is None or d2 is None:
        raise RuntimeError("no features")
    m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [x for x, y in m if x.distance < 0.75 * y.distance]
    if len(good) < 40:
        raise RuntimeError(f"too few matches: {len(good)}")
    p1 = np.float32([k1[t.queryIdx].pt for t in good]) / scale
    p2 = np.float32([k2[t.trainIdx].pt for t in good]) / scale
    H, mask = cv2.findHomography(p1, p2, cv2.RANSAC, 4.0)
    if H is None or mask.sum() < 30:
        raise RuntimeError("homography failed")
    return H, int(mask.sum())


def measure_pair(rgb_i: np.ndarray, rgb_j: np.ndarray,
                 block_h: int = 24, block_w: int = 256,
                 step_y: int = 8, step_x: int = 64, search: int = 40,
                 min_score: float = 0.45, max_peak_ratio: float = 0.75,
                 veg_i: np.ndarray | None = None, veg_max: float = 0.45):
    """Block matches of frame i against homography-warped frame j.

    Returns dict with arrays: y_i, x_i (block centers in i), du, dv (i minus
    warped-j displacement), w (scores), y_j, x_j (source position in frame j
    for the matched content, via the homography), plus H (j->i), ninl.
    """
    gi = cv2.cvtColor(rgb_i, cv2.COLOR_BGR2GRAY)
    gj = cv2.cvtColor(rgb_j, cv2.COLOR_BGR2GRAY)
    H, ninl = register_pair(gi, gj)
    Hh, Ww = gi.shape
    ref = cv2.warpPerspective(gj, H, (Ww, Hh), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.full_like(gj, 255), H, (Ww, Hh)) > 128
    a = _prep(gi)
    b = _prep(ref)
    Hinv = np.linalg.inv(H)

    out = {k: [] for k in ("y_i", "x_i", "du", "dv", "w", "y_j", "x_j")}
    for y0 in range(search, Hh - block_h - search, step_y):
        for x0 in range(search + 8, Ww - block_w - search - 8, step_x):
            if not valid[y0 - search:y0 + block_h + search,
                         x0 - search:x0 + block_w + search].all():
                continue
            if veg_i is not None and veg_i[y0 + block_h // 2,
                                           x0 + block_w // 2] > veg_max:
                continue
            tpl = a[y0:y0 + block_h, x0:x0 + block_w]
            if tpl.std() < 0.25:
                continue
            # periodicity guard: corrugated roofs carry the same rib pitch in
            # BOTH frames, so matches can lock one rib off with high
            # confidence and imprint chevrons (visual review round 1).
            # A strong secondary peak in the block's x-autocorrelation marks
            # such blocks; skip them.
            prof = tpl.mean(axis=0)
            prof = prof - prof.mean()
            ac = np.correlate(prof, prof, mode="full")[len(prof) - 1:]
            if ac[0] > 1e-6:
                ac = ac / ac[0]
                # lag>=8 only: shorter lags are dominated by the bandpass
                # blur's own autocorrelation and reject everything
                if len(ac) > 40 and np.max(ac[8:40]) > 0.55:
                    continue
            win = b[y0 - search:y0 + block_h + search,
                    x0 - search:x0 + block_w + search]
            res = cv2.matchTemplate(win, tpl, cv2.TM_CCOEFF_NORMED)
            _, mv, _, (mx_, my_) = cv2.minMaxLoc(res)
            if (mv < min_score or mx_ in (0, res.shape[1] - 1)
                    or my_ in (0, res.shape[0] - 1)):
                continue
            r2m = res.copy()
            r2m[max(0, my_ - 4):my_ + 5, max(0, mx_ - 6):mx_ + 7] = -1
            if r2m.max() > max_peak_ratio * mv:
                continue
            d = res[my_, mx_ - 1] - 2 * res[my_, mx_] + res[my_, mx_ + 1]
            sdx = (np.clip((res[my_, mx_ - 1] - res[my_, mx_ + 1]) / (2 * d), -1, 1)
                   if abs(d) > 1e-9 else 0.0)
            d = res[my_ - 1, mx_] - 2 * res[my_, mx_] + res[my_ + 1, mx_]
            sdy = (np.clip((res[my_ - 1, mx_] - res[my_ + 1, mx_]) / (2 * d), -1, 1)
                   if abs(d) > 1e-9 else 0.0)
            du = -((mx_ + sdx) - search)   # i content displaced +x vs warped j
            dv = -((my_ + sdy) - search)
            xc = x0 + block_w / 2.0
            yc = y0 + block_h / 2.0
            # where this content sits in frame j (through the homography,
            # at the matched = corrected position)
            px, py = xc - du, yc - dv
            q = Hinv @ np.array([px, py, 1.0])
            out["y_i"].append(yc)
            out["x_i"].append(xc)
            out["du"].append(du)
            out["dv"].append(dv)
            out["w"].append(float(mv))
            out["x_j"].append(q[0] / q[2])
            out["y_j"].append(q[1] / q[2])
    return {k: np.array(v) for k, v in out.items()} | {"H": H, "ninl": ninl}
