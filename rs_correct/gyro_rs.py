"""Gyro-based rolling-shutter ("jello") correction for Parrot Sequoia RGB images.

Physical model
--------------
The RGB sensor reads its 3456 rows over ~164 ms (LineReadoutTime = 47.5 us/line).
Row y of the stored image is exposed at

    t(y) = t0 + s * y * tau            s in {+1,-1}: readout direction

While reading, the camera vibrates. The embedded 1 kHz gyro gives angular
velocity omega(t); integrating yields the orientation trajectory theta(t)
(small-angle rotation vector, IMU axes). The camera-frame rotation is

    delta(t) = R_ic @ (theta(t) - theta_ref)          R_ic: IMU->camera axis map

For a small rotation delta = (dX, dY, dZ) (camera axes: X right, Y down,
Z out the lens) a scene point imaged at (u, v) [offsets from the principal
point] moves by the standard rotational flow

    du = dX*(u*v/f)      - dY*(f + u^2/f) + dZ*( v)
    dv = dX*(f + v^2/f)  - dY*(u*v/f)     + dZ*(-u)

Rectification samples the recorded image at p' = p + D(p; delta(y')) where y'
solves the scalar fixed point y' = y + dv(p; delta(y')) (the displacement felt
by a row depends on the time that row was actually read).

Calibration (t0, s, R_ic) is estimated from data: measured per-row wobble
signals (from cross-band registration against the global-shutter mono sensors,
or from straight-edge tracking) are regressed on the integrated gyro, linear
in vec(R_ic) for each candidate (t0, s).
"""

from __future__ import annotations

import numpy as np

from sequoia_meta import SequoiaRgbMeta, integrate_gyro


# ----------------------------------------------------------------------------
# row timing
# ----------------------------------------------------------------------------

def row_times_us(meta: SequoiaRgbMeta, t0_us: float, direction: int,
                 rows: np.ndarray | None = None) -> np.ndarray:
    """Gyro-clock time at which each stored row was read.

    direction=+1: stored row 0 read first; -1: stored row H-1 read first
    (t0_us is always the time of the FIRST row read).
    """
    if rows is None:
        rows = np.arange(meta.height)
    y = rows if direction > 0 else (meta.height - 1 - rows)
    return t0_us + y * meta.tau_line_us


def theta_interp(meta: SequoiaRgbMeta, t_query_us: np.ndarray) -> np.ndarray:
    t, theta = integrate_gyro(meta)
    out = np.empty((len(t_query_us), 3))
    for a in range(3):
        out[:, a] = np.interp(t_query_us, t, theta[:, a])
    return out


# ----------------------------------------------------------------------------
# rotational flow
# ----------------------------------------------------------------------------

def flow_basis(u: np.ndarray, v: np.ndarray, f: float):
    """A_u, A_v with du = A_u @ delta, dv = A_v @ delta (delta in camera axes).

    Returns arrays shaped (*u.shape, 3).
    """
    A_u = np.stack([u * v / f, -(f + u * u / f), v], axis=-1)
    A_v = np.stack([f + v * v / f, -(u * v / f), -u], axis=-1)
    return A_u, A_v


# ----------------------------------------------------------------------------
# calibration
# ----------------------------------------------------------------------------

def fit_axis_map(datasets, t0_rel_grid_us, directions=(1, -1), trend_deg=3):
    """Joint calibration of (t0_rel, direction, R_ic).

    datasets: list of dicts, one per measurement signal:
        meta   : SequoiaRgbMeta of the image the signal came from
        rows   : (N,) stored row indices
        u, v   : (N,) pixel offsets from principal point where measured
                 (scalars allowed)
        obs    : (N,) observed displacement [px]
        comp   : 'x' or 'y' - which displacement component obs is
    t0_rel_grid_us: candidate offsets of readout start relative to the START
        of each image's IMU window (assumed a firmware constant across images).

    Returns dict(best) with keys r2, t0_rel, direction, R_ic (3x3), per-signal
    residual rms, predicted signals.
    """
    best = None
    for direction in directions:
        for t0_rel in t0_rel_grid_us:
            blocks_A, blocks_b, meta_cols = [], [], []
            for ds in datasets:
                meta = ds["meta"]
                f = meta.focal_px
                rows = np.asarray(ds["rows"], float)
                n = len(rows)
                u = np.broadcast_to(np.asarray(ds["u"], float), (n,))
                v = np.broadcast_to(np.asarray(ds["v"], float), (n,))
                t0 = meta.imu_t_us[0] + t0_rel
                th = theta_interp(meta, row_times_us(meta, t0, direction, rows.astype(int)))
                A_u, A_v = flow_basis(u, v, f)
                A_geom = A_u if ds["comp"] == "x" else A_v      # (n,3)
                # dx = A_geom @ R_ic @ theta  ->  linear in vec(R_ic):
                # sum_jk A_geom[:,j] * theta[:,k] * R[j,k]
                X = np.einsum("nj,nk->njk", A_geom, th).reshape(n, 9)
                # nuisance trend per signal
                tt = (rows - rows.mean()) / max(rows.std(), 1.0)
                T = np.vander(tt, trend_deg + 1)
                blocks_A.append((X, T))
                blocks_b.append(np.asarray(ds["obs"], float))
            # assemble block-diagonal trend columns
            n_tot = sum(len(b) for b in blocks_b)
            n_trend = sum(T.shape[1] for _, T in blocks_A)
            A = np.zeros((n_tot, 9 + n_trend))
            b = np.concatenate(blocks_b)
            r0 = 0
            c0 = 9
            for (X, T), bb in zip(blocks_A, blocks_b):
                n = len(bb)
                A[r0 : r0 + n, :9] = X
                A[r0 : r0 + n, c0 : c0 + T.shape[1]] = T
                r0 += n
                c0 += T.shape[1]
            coef, *_ = np.linalg.lstsq(A, b, rcond=None)
            resid = b - A @ coef
            # R^2 vs trend-only baseline
            A_t = A[:, 9:]
            coef_t, *_ = np.linalg.lstsq(A_t, b, rcond=None)
            resid_t = b - A_t @ coef_t
            r2 = 1.0 - float(resid @ resid) / max(float(resid_t @ resid_t), 1e-12)
            if best is None or r2 > best["r2"]:
                best = {
                    "r2": r2,
                    "t0_rel_us": float(t0_rel),
                    "direction": int(direction),
                    "R_ic": coef[:9].reshape(3, 3),
                    "coef": coef,
                    "resid_rms": float(np.sqrt(np.mean(resid**2))),
                    "baseline_rms": float(np.sqrt(np.mean(resid_t**2))),
                }
    return best


# ----------------------------------------------------------------------------
# correction
# ----------------------------------------------------------------------------

def camera_delta_per_row(meta: SequoiaRgbMeta, t0_rel_us: float, direction: int,
                         R_ic: np.ndarray, detrend_deg: int = 1) -> np.ndarray:
    """delta(y): camera-frame small-rotation vector for every stored row.

    detrend_deg: polynomial (in time) removed from each component over the
    frame. This keeps the rigid part of the motion (absorbed by camera pose /
    gyro bias) out of the warp so the corrected image stays close to the
    original framing. deg>=1 also cancels gyro-bias drift.
    """
    t0 = meta.imu_t_us[0] + t0_rel_us
    t_rows = row_times_us(meta, t0, direction)
    th = theta_interp(meta, t_rows)          # (H,3) IMU axes
    delta = th @ R_ic.T                      # camera axes
    x = (t_rows - t_rows.mean()) / (t_rows.std() + 1e-9)
    V = np.vander(x, detrend_deg + 1)
    coef, *_ = np.linalg.lstsq(V, delta, rcond=None)
    return delta - V @ coef


def build_remap(meta: SequoiaRgbMeta, delta: np.ndarray, strength: float = 1.0,
                n_iter: int = 3):
    """Full-resolution inverse maps (map_x, map_y) for cv2.remap.

    output(x, y) = input(x + du(x,y'), y + dv(x,y')) with the fixed point
    y' = y + dv(x, y') iterated n_iter times.
    """
    H, W = meta.height, meta.width
    f = meta.focal_px
    cx, cy = meta.principal_px if meta.principal_px else (W / 2.0, H / 2.0)
    d = strength * delta                          # (H,3)

    xs = np.arange(W, dtype=np.float32)
    u_row = xs - cx                               # (W,)
    map_x = np.empty((H, W), dtype=np.float32)
    map_y = np.empty((H, W), dtype=np.float32)

    rows = np.arange(H, dtype=np.float64)
    # Precompute per-row delta lookup (interpolated at fractional rows)
    def delta_at(yq):
        yq = np.clip(yq, 0, H - 1)
        i0 = np.floor(yq).astype(int)
        i1 = np.minimum(i0 + 1, H - 1)
        w1 = yq - i0
        return d[i0] * (1 - w1)[..., None] + d[i1] * w1[..., None]

    for y in range(H):
        v0 = y - cy
        yq = np.full(W, float(y))
        for _ in range(n_iter):
            dl = delta_at(yq)                     # (W,3)
            dv = (f + v0 * v0 / f) * dl[:, 0] - (u_row * v0 / f) * dl[:, 1] - u_row * dl[:, 2]
            yq = y + dv
        dl = delta_at(yq)
        dv = (f + v0 * v0 / f) * dl[:, 0] - (u_row * v0 / f) * dl[:, 1] - u_row * dl[:, 2]
        du = (u_row * v0 / f) * dl[:, 0] - (f + u_row * u_row / f) * dl[:, 1] + v0 * dl[:, 2]
        map_x[y] = xs + du.astype(np.float32)
        map_y[y] = (y + dv).astype(np.float32)
    return map_x, map_y


def correct_image(img, map_x, map_y, interpolation=None):
    import cv2

    if interpolation is None:
        interpolation = cv2.INTER_CUBIC
    return cv2.remap(img, map_x, map_y, interpolation, borderMode=cv2.BORDER_REPLICATE)
