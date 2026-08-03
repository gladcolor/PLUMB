"""Joint neighbor-overlap jello restoration (sliding-window bundle).

For each capture i the trajectory delta_i is estimated from
  - its own cross-band block samples (vs the global-shutter RED band), and
  - same-modality pair samples with neighbors i-1 and i+1 (measure_pair),
solved jointly for (delta_{i-1}, delta_i, delta_{i+1}) with fit_joint_pair
extended over the window. Pair and cross-band measurements are cached on disk
and shared between windows, so each new frame costs ~1 cross-band + 1 pair
measurement (~90 s).

Usage:
    python restore_joint.py [--select 12,13] [--limit N] [--out-dir ...]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import dataset_index
import direct_correct as dc
import global_solve as gs
import jpeg_meta
import measure_wobble as mw
import neighbor_measure as nm
import xband

DATA = (r"D:\OneDrive_Emory\OneDrive - Emory"
        r"\EC-ENV Next Gen LSM Ethiopia - General\Drone Data Jigjiga with Beka"
        r"\clustr16_raw data\1781960332355_remote")
OUT = os.path.abspath(os.path.join(_HERE, "..", "restored_joint"))
CACHE = os.path.abspath(os.path.join(_HERE, "..", "analysis", "cache_joint"))
F, PP = mw.F_PX, mw.PP_PX


def veg_map(rgb):
    f32 = rgb.astype(np.int16)
    exg = 2 * f32[:, :, 1] - f32[:, :, 2] - f32[:, :, 0]
    return cv2.blur((exg > max(20, np.percentile(exg, 60))).astype(np.float32),
                    (31, 31))


def hp(delta, cutoff=500.0):
    out = delta.copy()
    for a in range(3):
        out[:, a] -= gaussian_filter1d(delta[:, a], cutoff / 2.355)
    return out


def coverage_weight(blocks_i: dict, pair: dict, height: int,
                    max_gap: float = 120.0):
    """Per-row confidence in [0,1]: 1 near measured rows, fading to 0 across
    gaps and beyond the first/last measurement. Prevents the spline from
    EXTRAPOLATING trajectory into unmeasured rows (the edge smear/tear bands
    found in visual review round 1)."""
    ys = sorted(set(list(blocks_i.keys()) + list(np.asarray(pair["y_i"]))))
    w = np.zeros(height)
    if not ys:
        return w
    ys = np.asarray(ys, float)
    rows = np.arange(height, dtype=float)
    idx = np.clip(np.searchsorted(ys, rows), 1, len(ys) - 1)
    dist = np.minimum(np.abs(rows - ys[idx - 1]), np.abs(ys[idx] - rows))
    w = np.clip(1.5 - dist / max_gap, 0.0, 1.0)
    return gaussian_filter1d(w, 20.0)


class Flight:
    def __init__(self, data_dir, bias):
        self.caps = dataset_index.index_captures(data_dir)
        self.bias = bias
        self._rgb = {}

    def rgb(self, n):
        if n not in self._rgb:
            if len(self._rgb) > 3:          # keep the cache tiny
                self._rgb.pop(next(iter(self._rgb)))
            self._rgb[n] = cv2.imread(
                self.caps[n]["RGB"],
                cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
        return self._rgb[n]

    def crossband(self, n):
        path = os.path.join(CACHE, f"xb_{n:04d}.npz")
        if os.path.exists(path):
            z = np.load(path, allow_pickle=True)
            return z["blocks"].item()
        rgb = self.rgb(n)
        mono = xband.load_pair(self.caps[n]["RGB"], self.caps[n]["RED"])[1]
        m = mw.measure(rgb, mono, self.bias, block_h=24, block_w=256,
                       step_y=8, step_x=64, min_score=0.35, search=24)
        np.savez_compressed(path, blocks=np.array(m["blocks"], dtype=object))
        return m["blocks"]

    def pair(self, ni, nj):
        path = os.path.join(CACHE, f"pair_{ni:04d}_{nj:04d}.npz")
        if os.path.exists(path):
            z = np.load(path)
            return {k: z[k] for k in
                    ("y_i", "x_i", "du", "dv", "w", "y_j", "x_j")}
        p = nm.measure_pair(self.rgb(ni), self.rgb(nj),
                            veg_i=veg_map(self.rgb(ni)))
        np.savez_compressed(path, **{k: p[k] for k in
                                     ("y_i", "x_i", "du", "dv", "w",
                                      "y_j", "x_j")})
        return p


def solve_frame(fl: Flight, n, nums):
    """delta for frame n from window (n, n+1) [and (n-1, n) via cache]."""
    H0, W0 = 3456, 4608
    xb_i = fl.crossband(n)
    partners = [m for m in (n + 1, n - 1) if m in nums]
    best = None
    for m_ in partners:
        try:
            if m_ > n:
                pair = fl.pair(n, m_)
                xb_j = fl.crossband(m_)
                j = gs.fit_joint_pair(xb_i, xb_j, pair, H0, W0, F, PP,
                                      lam=3e3)
                delta = j["delta_i"]
            else:
                pair = fl.pair(m_, n)
                xb_j = fl.crossband(m_)
                j = gs.fit_joint_pair(xb_j, xb_i, pair, H0, W0, F, PP,
                                      lam=3e3)
                delta = j["delta_j"]
            score = -(j["resid_pair_rms"] or 99)
            if len(pair["y_i"]) < 1500:
                continue
            if best is None or score > best[0]:
                best = (score, delta, j, m_)
        except (RuntimeError, cv2.error) as e:
            print(f"  pair ({n},{m_}) failed: {e}", flush=True)
    if best is None:
        raise RuntimeError("no usable neighbor pair")
    return best[1], best[2], best[3]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=DATA)
    ap.add_argument("--out-dir", default=OUT)
    ap.add_argument("--grids-dir", default=None)
    ap.add_argument("--select", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--skip-existing", action=argparse.BooleanOptionalAction,
                    default=True)
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    # per-flight cache: capture numbers repeat across flights
    global CACHE
    CACHE = os.path.join(os.path.dirname(CACHE.rstrip("\\/")),
                         "cache_joint_" + os.path.basename(
                             os.path.normpath(args.data_dir)))
    os.makedirs(CACHE, exist_ok=True)

    bias = mw.load_bias(os.path.join(args.grids_dir, "bias_field.npz")
                        if args.grids_dir else None)
    fl = Flight(args.data_dir, bias)
    nums = sorted(fl.caps)
    todo = nums
    if args.select.strip():
        want = {int(t) for t in args.select.split(",")}
        todo = [n for n in nums if n in want]
    if args.limit:
        todo = todo[:args.limit]

    import json
    recs = []
    for i, n in enumerate(todo, 1):
        t0 = time.time()
        out_path = os.path.join(args.out_dir,
                                os.path.basename(fl.caps[n]["RGB"]))
        rec = {"capture": n, "status": "ok"}
        try:
            if args.skip_existing and os.path.exists(out_path):
                rec["status"] = "skipped"
            else:
                delta, j, partner = solve_frame(fl, n, nums)
                d = hp(delta)
                pair_used = fl.pair(min(n, partner), max(n, partner))
                pair_rows = {"y_i": pair_used["y_i"] if partner > n
                             else pair_used["y_j"]}
                d *= coverage_weight(fl.crossband(n), pair_rows,
                                     d.shape[0])[:, None]
                # hard physical bound: no per-row shift may exceed ~30 px
                # (spline can diverge in low-support regions; feathering a
                # diverging value is not enough - clip in pixel units)
                np.clip(d, -30.0 / F, 30.0 / F, out=d)
                amp = float(np.std(-F * d[:, 1]))
                rec.update(partner=partner, amp=round(amp, 2),
                           pair_resid=round(j["resid_pair_rms"] or -1, 2),
                           xb_resid=round(j["resid_xb_rms"] or -1, 2),
                           n_pair=j["n_pair_eq"])
                rgb = fl.rgb(n)
                mx, my = dc.build_remap_delta(rgb.shape, d, F, PP)
                corr = dc.correct_image(rgb, mx, my)
                jpeg_meta.imwrite_with_meta(out_path, corr,
                                            fl.caps[n]["RGB"],
                                            quality=args.quality)
        except Exception as e:  # noqa: BLE001
            rec["status"] = "failed"
            rec["reason"] = str(e)
        rec["elapsed_s"] = round(time.time() - t0, 1)
        recs.append(rec)
        print(f"[{i}/{len(todo)}] {n:04d} {rec['status']} "
              f"amp={rec.get('amp')} pair_resid={rec.get('pair_resid')} "
              f"({rec['elapsed_s']:.0f}s)", flush=True)
    with open(os.path.join(args.out_dir, "joint_report.json"), "w") as fjson:
        json.dump(recs, fjson, indent=1)
    ok = [r for r in recs if r["status"] == "ok"]
    print(f"done: {len(ok)}/{len(recs)} ok", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
