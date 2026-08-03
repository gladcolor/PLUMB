"""Full cluster13 processing: per flight, (1) build the flight's own bias
field, (2) joint neighbor-overlap restoration, (3) acceptance gate with
fallback to the ORIGINAL image (do no harm).

Outputs: jello_restore/cluster13_restored/<flight>/ + per-flight reports.
Designed to run detached overnight (~1591 photos, ~60-90 s each).
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import build_bias
import dataset_index
import restore_joint

ROOT = (r"D:\OneDrive_Emory\OneDrive - Emory"
        r"\EC-ENV Next Gen LSM Ethiopia - General\Drone Data Jigjiga with Beka"
        r"\cluster13_raw data\cluster13_raw data")
OUT_ROOT = os.path.abspath(os.path.join(_HERE, "..", "cluster13_restored"))
GRIDS_ROOT = os.path.abspath(os.path.join(_HERE, "..", "analysis",
                                          "grids_cluster13"))
MAX_PAIR_RESID = 3.5
MAX_AMP = 25.0


def gate(flight_out: str, data_dir: str):
    rep_path = os.path.join(flight_out, "joint_report.json")
    if not os.path.exists(rep_path):
        return
    recs = json.load(open(rep_path))
    caps = dataset_index.index_captures(data_dir)
    kept = replaced = 0
    for r in recs:
        files = caps.get(r["capture"])
        if not files or "RGB" not in files:
            continue
        name = os.path.basename(files["RGB"])
        jp = os.path.join(flight_out, name)
        ok = (r["status"] == "ok"
              and (r.get("pair_resid") or 99) <= MAX_PAIR_RESID
              and (r.get("amp") or 99) <= MAX_AMP)
        if ok and os.path.exists(jp):
            kept += 1
            r["gate"] = "kept"
        else:
            shutil.copy2(files["RGB"], jp)
            replaced += 1
            r["gate"] = "original_kept"
    json.dump(recs, open(os.path.join(flight_out,
                                      "joint_report_gated.json"), "w"),
              indent=1)
    print(f"GATE {os.path.basename(flight_out)}: kept={kept} "
          f"original={replaced}", flush=True)


def main():
    flights = sorted(d for d in glob.glob(os.path.join(ROOT, "*_remote"))
                     if os.path.isdir(d))
    print(f"{len(flights)} flights", flush=True)
    for fdir in flights:
        fname = os.path.basename(fdir)
        gdir = os.path.join(GRIDS_ROOT, fname)
        odir = os.path.join(OUT_ROOT, fname)
        os.makedirs(gdir, exist_ok=True)
        os.makedirs(odir, exist_ok=True)
        print(f"=== {fname}", flush=True)
        try:
            if not os.path.exists(os.path.join(gdir, "bias_field.npz")):
                build_bias.main(["--data-dir", fdir, "--out-dir", gdir,
                                 "--bands", "RED", "--every", "12"])
            restore_joint.main(["--data-dir", fdir, "--grids-dir", gdir,
                                "--out-dir", odir])
            gate(odir, fdir)
        except Exception as e:  # noqa: BLE001
            print(f"FLIGHT {fname} FAILED: {e}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
