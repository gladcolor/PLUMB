"""Build the static lens-mismatch bias field(s) for one flight folder.

The bias field is the per-block median displacement between the RGB and a
mono band across many captures of the SAME flight: the rolling-shutter wobble
averages out (random phase) while the fixed fisheye-vs-perspective lens
mismatch remains. It must be (re)built per flight: mount/thermal drift shifts
it by ~1 px between days, which otherwise leaks into the wobble measurement
and inflates the apparent SNR (see FINDINGS.md, capture-0032 case study).

Usage:
    python build_bias.py --data-dir <flight folder> --out-dir <grids dir>
                         [--bands RED,GRE,REG] [--every 10]
Writes <out-dir>/bias_field.npz (RED) and bias_field_<BAND>.npz (others).
"""

from __future__ import annotations

import argparse
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import dataset_index
import xband

CHAN = {"RED": 2, "GRE": 1, "REG": 2, "NIR": 2}


def build_band(folder: str, band: str, every: int, out_path: str):
    caps = dataset_index.index_captures(folder)
    nums = sorted(caps)[::every]
    stack_dx, stack_dy = [], []
    g = None
    for num in nums:
        files = caps[num]
        if "RGB" not in files or band not in files:
            continue
        try:
            rgb, mono8 = xband.load_pair(files["RGB"], files[band])
            H, ninl, rms = xband.register_global(rgb, mono8, CHAN[band])
            g = xband.block_grid_displacement(rgb, mono8, H, CHAN[band])
            stack_dx.append(g["dx"])
            stack_dy.append(g["dy"])
            print(f"  {band} {num:04d}: inliers={ninl}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"  {band} {num:04d}: skipped ({e})", flush=True)
    if len(stack_dx) < 5:
        print(f"  {band}: only {len(stack_dx)} usable captures - no bias saved")
        return False
    DX = np.stack(stack_dx)
    DY = np.stack(stack_dy)
    n_valid = np.isfinite(DX).sum(axis=0)
    bdx = np.nanmedian(DX, axis=0)
    bdy = np.nanmedian(DY, axis=0)
    enough = n_valid >= max(5, DX.shape[0] // 3)
    bdx[~enough] = np.nan
    bdy[~enough] = np.nan
    np.savez(out_path, xc=g["xc"], yc=g["yc"], bias_dx=bdx, bias_dy=bdy,
             n_valid=n_valid)
    print(f"  {band}: saved {out_path} (support {enough.sum()}/{enough.size})",
          flush=True)
    return True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--bands", default="RED,GRE,REG")
    ap.add_argument("--every", type=int, default=10,
                    help="use every Nth capture")
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)
    for band in [b.strip().upper() for b in args.bands.split(",") if b.strip()]:
        name = "bias_field.npz" if band == "RED" else f"bias_field_{band}.npz"
        build_band(args.data_dir, band, args.every,
                   os.path.join(args.out_dir, name))
    return 0


if __name__ == "__main__":
    sys.exit(main())
