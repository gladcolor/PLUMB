"""Global regularized estimation of the per-row camera rotation trajectory.

Instead of fitting 3 rotation angles independently per row-bin (thousands of
free parameters, weak per-parameter support), the whole trajectory delta(y)
is parametrized with linear B-spline knots every `knot_step` rows and ALL
block samples are solved jointly with a second-difference smoothness penalty
(P-spline) and IRLS robustness:

    min  sum_i w_i ( [du_i;dv_i] - A(u_i,v_i) B(y_i) c )^2
       + lam * sum_axis || D2 (f * c_axis) ||^2

where B interpolates knot values c (n_knots x 3) to row y. ~50k samples over
~900 unknowns gives ~50-100x redundancy per parameter, so scenes whose
per-row SNR is too low for local fits still yield stable trajectories.

Validation is built in: split-half cross-validation (fit on even samples,
predict odd ones) measures how much of the held-out variance the trajectory
explains. cv_r2 > ~0.2-0.3 means the recovered wobble is real; below that the
capture should be left unchanged. The smoothness weight lam is selected
automatically by cross-validation over a small grid.
"""

from __future__ import annotations

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve


def _flatten_samples(blocks: dict):
    """blocks: {row_y: array (du, dv, weight, x_center)} -> flat arrays."""
    ys, du, dv, w, xc = [], [], [], [], []
    for y, blk in blocks.items():
        for r in blk:
            ys.append(float(y))
            du.append(r[0])
            dv.append(r[1])
            w.append(max(r[2], 1e-3))
            xc.append(r[3])
    return (np.array(ys), np.array(du), np.array(dv), np.array(w),
            np.array(xc))


def _design(ys, du, dv, w, xc, height, f, pp, knot_step):
    """Sparse design matrix over spline knot coefficients (n_k x 3)."""
    cx, cy = pp
    knots = np.arange(0, height + knot_step, knot_step, dtype=float)
    n_k = len(knots)

    rows_i, cols_j, vals, b, ww, samp = [], [], [], [], [], []
    r = 0
    for i in range(len(ys)):
        y = ys[i]
        u = xc[i] - cx
        v = y - cy
        # linear interpolation weights over knots
        k = min(int(y // knot_step), n_k - 2)
        t = (y - knots[k]) / knot_step
        # du equation
        Au = (u * v / f, -(f + u * u / f), v)
        Av = (f + v * v / f, -(u * v / f), -u)
        eqs = [(Au, du[i])]
        if np.isfinite(dv[i]):
            eqs.append((Av, dv[i]))
        for A_coef, rhs in eqs:
            for a in range(3):
                c0 = k * 3 + a
                rows_i += [r, r]
                cols_j += [c0, c0 + 3]
                vals += [A_coef[a] * (1 - t), A_coef[a] * t]
            b.append(rhs)
            ww.append(w[i])
            samp.append(i)
            r += 1
    A = sparse.csr_matrix((vals, (rows_i, cols_j)), shape=(r, n_k * 3))
    return A, np.array(b), np.array(ww), knots, np.array(samp)


def _penalty(n_k, f, knot_step):
    """Second-difference penalty rows for each axis (px/row^2 units)."""
    rows_i, cols_j, vals = [], [], []
    r = 0
    scale = f / (knot_step ** 2)
    for a in range(3):
        for k in range(1, n_k - 1):
            for dk, c in ((-1, 1.0), (0, -2.0), (1, 1.0)):
                rows_i.append(r)
                cols_j.append((k + dk) * 3 + a)
                vals.append(c * scale)
            r += 1
    return sparse.csr_matrix((vals, (rows_i, cols_j)), shape=(r, n_k * 3))


def _solve(A, b, w, P, lam, robust_iters=2):
    wr = w.copy()
    coef = None
    for _ in range(robust_iters + 1):
        W = sparse.diags(wr)
        lhs = (A.T @ W @ A) + lam * (P.T @ P)
        rhs = A.T @ (wr * b)
        coef = spsolve(lhs.tocsc(), rhs)
        r = b - A @ coef
        s = np.median(np.abs(r)) * 1.4826 + 0.3
        wr = w / (1.0 + (r / (3 * s)) ** 2)
    return coef, b - A @ coef


def fit_global(blocks: dict, height: int, f: float, pp,
               knot_step: int = 12,
               lam_grid=(3e2, 3e3, 3e4, 3e5),
               robust_iters: int = 2):
    """Fit the global trajectory with CV-selected smoothness.

    Returns dict(delta[H,3], cv_r2, lam, resid_rms, n_samples).
    """
    ys, du, dv, w, xc = _flatten_samples(blocks)
    if len(ys) < 500:
        raise RuntimeError(f"too few samples for global solve: {len(ys)}")
    A, b, ww, knots, samp = _design(ys, du, dv, w, xc, height, f, pp, knot_step)
    n_k = len(knots)
    P = _penalty(n_k, f, knot_step)

    # split-half CV: assign whole SAMPLES (both their equations) to folds
    rng = np.random.default_rng(0)
    fold_of_sample = rng.integers(0, 2, size=len(ys))
    in_a = fold_of_sample[samp] == 0
    ia, ib_ = np.flatnonzero(in_a), np.flatnonzero(~in_a)
    def _cv_r2(lam):
        cA, _ = _solve(A[ia], b[ia], ww[ia], P, lam, robust_iters=1)
        resid = b[ib_] - A[ib_] @ cA
        mad_t = np.median(np.abs(b[ib_] - np.median(b[ib_]))) + 1e-9
        mad_r = np.median(np.abs(resid - np.median(resid)))
        return 1.0 - (mad_r / mad_t) ** 2

    best = None
    for lam in lam_grid:
        r2 = _cv_r2(lam)
        if best is None or r2 > best[0]:
            best = (r2, lam)
    cv_r2, lam = best
    # a trend-only fit (lam -> huge) predicts held-out samples using ONLY the
    # smooth component; the GAIN over it is the evidence that the estimated
    # wobble band is real (this is what separates real jello from artifacts)
    cv_trend = _cv_r2(1e9)
    cv_gain = cv_r2 - cv_trend

    coef, resid = _solve(A, b, ww, P, lam, robust_iters=robust_iters)
    c = coef.reshape(-1, 3)
    rows = np.arange(height, dtype=float)
    delta = np.empty((height, 3))
    k = np.minimum((rows // knot_step).astype(int), n_k - 2)
    t = (rows - knots[k]) / knot_step
    for a in range(3):
        delta[:, a] = c[k, a] * (1 - t) + c[k + 1, a] * t
    return dict(delta=delta, cv_r2=float(cv_r2), cv_gain=float(cv_gain),
                lam=float(lam),
                resid_rms=float(np.sqrt(np.mean(resid ** 2))),
                n_samples=int(len(ys)))


# ----------------------------------------------------------------------------
# joint two-frame solve with neighbor-pair coupling
# ----------------------------------------------------------------------------

def _spline_cols(y, knots, knot_step, base, coefs, a):
    n_k = len(knots)
    k = min(int(y // knot_step), n_k - 2)
    t = (y - knots[k]) / knot_step
    return ([base + k * 3 + a, base + (k + 1) * 3 + a],
            [coefs * (1 - t), coefs * t])


def fit_joint_pair(blocks_i: dict, blocks_j: dict, pair: dict,
                   height: int, width: int, f: float, pp,
                   knot_step: int = 12, lam: float = 3e3,
                   pair_gain: float = 3.0, cell: int = 640,
                   lam_par: float = 30.0, robust_iters: int = 2):
    """Jointly estimate delta_i and delta_j from each frame's cross-band
    blocks plus same-modality neighbor matches, with a coarse bilinear
    parallax nuisance field for the pair.

    Returns dict(delta_i[H,3], delta_j[H,3], resid_pair_rms, resid_xb_rms).
    """
    cx, cy = pp
    knots = np.arange(0, height + knot_step, knot_step, dtype=float)
    n_k = len(knots)
    ncx = width // cell + 2
    ncy = height // cell + 2
    base_i, base_j = 0, 3 * n_k
    base_g = 6 * n_k                      # parallax grid: du then dv planes
    n_par = ncx * ncy
    n_unk = base_g + 2 * n_par

    rows_i, cols_j_, vals, b, ww, fam = [], [], [], [], [], []
    r = 0

    def add_eq(cols, cvals, rhs, w, family):
        nonlocal r
        rows_i.extend([r] * len(cols))
        cols_j_.extend(cols)
        vals.extend(cvals)
        b.append(rhs)
        ww.append(w)
        fam.append(family)
        r += 1

    def flow(u, v):
        return ((u * v / f, -(f + u * u / f), v),
                (f + v * v / f, -(u * v / f), -u))

    def add_crossband(blocks, base):
        for y, blk in blocks.items():
            u_all = blk[:, 3] - cx
            v = y - cy
            for irow in range(len(blk)):
                u = u_all[irow]
                Au, Av = flow(u, v)
                for A_coef, rhs, okflag in ((Au, blk[irow, 0], True),
                                            (Av, blk[irow, 1],
                                             np.isfinite(blk[irow, 1]))):
                    if not okflag:
                        continue
                    cols, cvals = [], []
                    for a in range(3):
                        cc, vv = _spline_cols(y, knots, knot_step, base,
                                              A_coef[a], a)
                        cols += cc
                        cvals += vv
                    add_eq(cols, cvals, rhs, max(blk[irow, 2], 1e-3), 0)

    add_crossband(blocks_i, base_i)
    add_crossband(blocks_j, base_j)

    def par_cols(x, y, plane):
        gx = np.clip(x / cell, 0, ncx - 1.001)
        gy = np.clip(y / cell, 0, ncy - 1.001)
        i0, j0 = int(gy), int(gx)
        ty, tx = gy - i0, gx - j0
        basep = base_g + plane * n_par
        cols = [basep + i0 * ncx + j0, basep + i0 * ncx + j0 + 1,
                basep + (i0 + 1) * ncx + j0, basep + (i0 + 1) * ncx + j0 + 1]
        cvals = [(1 - ty) * (1 - tx), (1 - ty) * tx,
                 ty * (1 - tx), ty * tx]
        return cols, cvals

    n_pair = len(pair["y_i"])
    for s in range(n_pair):
        yi, xi = pair["y_i"][s], pair["x_i"][s]
        yj, xj = pair["y_j"][s], pair["x_j"][s]
        if not (0 <= yj < height and 0 <= xj < width):
            continue
        Au_i, Av_i = flow(xi - cx, yi - cy)
        Au_j, Av_j = flow(xj - cx, yj - cy)
        w = pair_gain * max(pair["w"][s], 1e-3)
        for comp, (Ai, Aj, rhs) in enumerate(
                ((Au_i, Au_j, pair["du"][s]), (Av_i, Av_j, pair["dv"][s]))):
            cols, cvals = [], []
            for a in range(3):
                cc, vv = _spline_cols(yi, knots, knot_step, base_i, Ai[a], a)
                cols += cc
                cvals += vv
                cc, vv = _spline_cols(yj, knots, knot_step, base_j, -Aj[a], a)
                cols += cc
                cvals += vv
            pc, pv = par_cols(xi, yi, comp)
            cols += pc
            cvals += pv
            add_eq(cols, cvals, rhs, w, 1)

    A = sparse.csr_matrix((vals, (rows_i, cols_j_)), shape=(r, n_unk))
    b = np.array(b)
    ww = np.array(ww)

    # penalties: smoothness on both trajectories + ridge/smoothness on parallax
    P1 = _penalty(n_k, f, knot_step)
    Z = sparse.csr_matrix(P1.shape)
    Pi = sparse.hstack([P1, sparse.csr_matrix((P1.shape[0],
                                               n_unk - 3 * n_k))])
    Pj = sparse.hstack([sparse.csr_matrix((P1.shape[0], 3 * n_k)), P1,
                        sparse.csr_matrix((P1.shape[0],
                                           n_unk - 6 * n_k))])
    Rg = sparse.hstack([sparse.csr_matrix((2 * n_par, base_g)),
                        sparse.identity(2 * n_par, format="csr")])
    P = sparse.vstack([Pi, Pj, np.sqrt(lam_par / max(lam, 1e-9)) * Rg]).tocsr()

    coef, resid = _solve(A, b, ww, P, lam, robust_iters=robust_iters)

    rows = np.arange(height, dtype=float)
    k = np.minimum((rows // knot_step).astype(int), n_k - 2)
    t = (rows - knots[k]) / knot_step
    out = {}
    fam = np.array(fam)
    for name, base in (("delta_i", base_i), ("delta_j", base_j)):
        c = coef[base:base + 3 * n_k].reshape(-1, 3)
        d = np.empty((height, 3))
        for a in range(3):
            d[:, a] = c[k, a] * (1 - t) + c[k + 1, a] * t
        out[name] = d
    out["resid_pair_rms"] = float(np.sqrt(np.mean(resid[fam == 1] ** 2))) \
        if (fam == 1).any() else None
    out["resid_xb_rms"] = float(np.sqrt(np.mean(resid[fam == 0] ** 2))) \
        if (fam == 0).any() else None
    out["n_pair_eq"] = int((fam == 1).sum())
    return out
