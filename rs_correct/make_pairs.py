"""Generate many SMALL before/after comparison pairs for careful review.

For each restored frame, pick the N windows with the strongest non-vegetation
edge structure (where wobble is visually judgeable) and save side-by-side
crops original|restored, labeled with capture + gate metrics.

    python make_pairs.py --data-dir <flight> --restored-dir <out> \
        --pairs-dir <review_pairs> [--per-frame 2] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import dataset_index

CW, CH = 560, 400          # crop size


def structure_windows(rgb, n, cw=CW, ch=CH):
    g = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, 3)
    f32 = rgb.astype(np.int16)
    exg = 2 * f32[:, :, 1] - f32[:, :, 2] - f32[:, :, 0]
    veg = (exg > max(20, np.percentile(exg, 60))).astype(np.float32)
    score = np.abs(gx) * (1 - cv2.blur(veg, (31, 31)))
    # coarse grid of window scores
    S = cv2.resize(cv2.blur(score, (63, 63)), (rgb.shape[1] // 64,
                                               rgb.shape[0] // 64))
    wins = []
    Sw = S.copy()
    for _ in range(n):
        j = np.unravel_index(np.argmax(Sw), Sw.shape)
        y, x = j[0] * 64, j[1] * 64
        y = int(np.clip(y - ch // 2, 0, rgb.shape[0] - ch))
        x = int(np.clip(x - cw // 2, 0, rgb.shape[1] - cw))
        wins.append((x, y))
        Sw[max(0, j[0] - ch // 64):j[0] + ch // 64,
           max(0, j[1] - cw // 64):j[1] + cw // 64] = 0
    return wins


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--restored-dir", required=True)
    ap.add_argument("--pairs-dir", required=True)
    ap.add_argument("--per-frame", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only-kept", action="store_true", default=False)
    args = ap.parse_args(argv)
    os.makedirs(args.pairs_dir, exist_ok=True)

    gated = {}
    gp = os.path.join(args.restored_dir, "joint_report_gated.json")
    if os.path.exists(gp):
        gated = {r["capture"]: r for r in json.load(open(gp))}

    caps = dataset_index.index_captures(args.data_dir)
    made = 0
    for num in sorted(caps):
        rec = gated.get(num, {})
        if args.only_kept and rec.get("gate") != "kept":
            continue
        name = os.path.basename(caps[num]["RGB"])
        rp = os.path.join(args.restored_dir, name)
        if not os.path.exists(rp):
            continue
        a = cv2.imread(caps[num]["RGB"],
                       cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
        b = cv2.imread(rp, cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
        if a is None or b is None:
            continue
        for k, (x, y) in enumerate(structure_windows(a, args.per_frame)):
            sep = np.full((CH, 8, 3), 255, np.uint8)
            side = np.hstack([a[y:y + CH, x:x + CW], sep,
                              b[y:y + CH, x:x + CW]])
            lbl = (f"{num:04d}.{k} {rec.get('gate','?')} "
                   f"pr={rec.get('pair_resid')} amp={rec.get('amp')}")
            cv2.rectangle(side, (0, 0), (side.shape[1], 20), (0, 0, 0), -1)
            cv2.putText(side, lbl + "  L=orig R=restored", (4, 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 120), 1)
            cv2.imwrite(os.path.join(args.pairs_dir,
                                     f"p{num:04d}_{k}.jpg"), side,
                        [cv2.IMWRITE_JPEG_QUALITY, 88])
            made += 1
        if args.limit and made >= args.limit:
            break
    print(f"made {made} pairs in {args.pairs_dir}", flush=True)


if __name__ == "__main__":
    main()
