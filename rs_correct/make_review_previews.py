"""Generate visual-review previews for every restored capture.

For each capture with an output in restored_rgb2: one JPEG with
  top: full frames side by side (original | restored), downscaled
  bottom: 1:1 zoom pair centered on the row with the largest applied
          correction (from the report's peak_row)
Written to jello_restore/review/prev_<num>.jpg
"""

from __future__ import annotations

import json
import os
import sys

import cv2
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import dataset_index

DATA = (r"D:\OneDrive_Emory\OneDrive - Emory"
        r"\EC-ENV Next Gen LSM Ethiopia - General\Drone Data Jigjiga with Beka"
        r"\clustr16_raw data\1781960332355_remote")
OUT = os.path.abspath(os.path.join(_HERE, "..", "restored_rgb2"))
REV = os.path.abspath(os.path.join(_HERE, "..", "review"))


def main(data_dir=DATA, out_dir=OUT, rev_dir=REV):
    os.makedirs(rev_dir, exist_ok=True)
    report = {r["capture"]: r for r in
              json.load(open(os.path.join(out_dir, "jello_report.json")))["records"]}
    caps = dataset_index.index_captures(data_dir)
    made = 0
    for num in sorted(caps):
        files = caps[num]
        if "RGB" not in files:
            continue
        name = os.path.basename(files["RGB"])
        out_path = os.path.join(out_dir, name)
        if not os.path.exists(out_path):
            continue
        rec = report.get(num, {})
        a = cv2.imread(files["RGB"], cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
        b = cv2.imread(out_path, cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
        if a is None or b is None:
            continue
        H, W = a.shape[:2]
        # top: full frames
        sep = np.full((H, 20, 3), 255, np.uint8)
        top = np.hstack([a, sep, b])
        sc = 1600.0 / top.shape[1]
        top = cv2.resize(top, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
        # bottom: zoom pair at peak correction row
        yc = int(rec.get("peak_row", H // 2))
        zh, zw = 460, 780
        y0 = int(np.clip(yc - zh // 2, 0, H - zh))
        x0 = (W - zw) // 2
        zsep = np.full((zh, 20, 3), 255, np.uint8)
        bot = np.hstack([a[y0:y0 + zh, x0:x0 + zw], zsep, b[y0:y0 + zh, x0:x0 + zw]])
        sc2 = top.shape[1] / bot.shape[1]
        bot = cv2.resize(bot, (top.shape[1], int(bot.shape[0] * sc2)),
                         interpolation=cv2.INTER_AREA)
        panel = np.vstack([top, np.full((8, top.shape[1], 3), 30, np.uint8), bot])
        status = rec.get("status", "?")
        bdx = rec.get("before_rms_dx")
        adx = rec.get("after_rms_dx")
        label = (f"cap {num:04d}  {status}  dx "
                 f"{'' if bdx is None else format(bdx, '.1f')}->"
                 f"{'n/a' if adx is None else format(adx, '.1f')} px   "
                 f"LEFT=ORIGINAL  RIGHT=RESTORED (zoom row {yc})")
        cv2.rectangle(panel, (0, 0), (panel.shape[1], 26), (0, 0, 0), -1)
        cv2.putText(panel, label, (8, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 255, 120), 1, cv2.LINE_AA)
        cv2.imwrite(os.path.join(rev_dir, f"prev_{num:04d}.jpg"), panel,
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        made += 1
    print(f"made {made} review previews in {rev_dir}", flush=True)


if __name__ == "__main__":
    main(*(sys.argv[1:] if len(sys.argv) > 1 else []))
