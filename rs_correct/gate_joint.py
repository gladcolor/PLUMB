"""Post-hoc acceptance gate for the joint neighbor-overlap restoration.

Empirical discriminator (user-verified examples): good joint solves explain
the neighbor matches to pair_resid <= ~3 px (0002: 2.34); bad ones do not
(0032: 5.38, visually worse). Frames failing the gate are replaced by the
conservative restored_rgb2 output (verified warp or pristine original).

    python gate_joint.py [--max-pair-resid 3.5] [--max-amp 25]
"""
import argparse
import json
import os
import shutil
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
JOINT = os.path.abspath(os.path.join(_HERE, "..", "restored_joint"))
SAFE = os.path.abspath(os.path.join(_HERE, "..", "restored_rgb2"))

ap = argparse.ArgumentParser()
ap.add_argument("--max-pair-resid", type=float, default=3.5)
ap.add_argument("--max-amp", type=float, default=25.0)
a = ap.parse_args()

recs = json.load(open(os.path.join(JOINT, "joint_report.json")))
import glob
name_of = {}
for p in glob.glob(os.path.join(SAFE, "IMG_*_RGB.JPG")):
    num = int(os.path.basename(p).split("_")[3])
    name_of[num] = os.path.basename(p)

kept, replaced, missing = 0, 0, 0
for r in recs:
    n = r["capture"]
    name = name_of.get(n)
    if name is None:
        continue
    jp = os.path.join(JOINT, name)
    ok = (r["status"] in ("ok", "skipped")
          and (r.get("pair_resid") or 99) <= a.max_pair_resid
          and (r.get("amp") or 99) <= a.max_amp)
    # 'skipped' records carry no metrics (pre-existing file): treat as keep
    if r["status"] == "skipped":
        ok = True
    if ok and os.path.exists(jp):
        kept += 1
        r["gate"] = "kept"
    else:
        src = os.path.join(SAFE, name)
        if os.path.exists(src):
            shutil.copy2(src, jp)
            replaced += 1
            r["gate"] = "replaced_with_safe"
        else:
            missing += 1
            r["gate"] = "missing"
json.dump(recs, open(os.path.join(JOINT, "joint_report_gated.json"), "w"),
          indent=1)
print(f"gated: kept={kept} replaced={replaced} missing={missing}")
