"""Test the jello restoration on sample captures from every flight folder
under the Jigjiga parent directory (same Sequoia unit, serial ...000020).

For each flight: pick 3 spread-out captures, restore them into
jello_restore/variant_tests/<flight>/, and collect the per-capture records
into one sweep report.
"""

from __future__ import annotations

import glob
import json
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import dataset_index
import restore_rgb

ROOT = (r"D:\OneDrive_Emory\OneDrive - Emory"
        r"\EC-ENV Next Gen LSM Ethiopia - General\Drone Data Jigjiga with Beka")
OUT_ROOT = os.path.abspath(os.path.join(_HERE, "..", "variant_tests"))
SKIP = {"1781960332355_remote"}  # the fully-processed flight


def main():
    folders = sorted(set(os.path.dirname(p) for p in
                         glob.glob(ROOT + r"\**\*_RGB.JPG", recursive=True)))
    sweep = {}
    for folder in folders:
        flight = os.path.basename(folder)
        if flight in SKIP:
            continue
        nums = sorted(dataset_index.index_captures(folder))
        if len(nums) < 6:
            continue
        picks = [nums[len(nums) // 6], nums[len(nums) // 2],
                 nums[5 * len(nums) // 6]]
        out_dir = os.path.join(OUT_ROOT, flight)
        print(f"=== {flight}: captures {picks}", flush=True)
        restore_rgb.main([
            "--data-dir", folder, "--out-dir", out_dir,
            "--select", ",".join(str(n) for n in picks),
            "--jobs", "3", "--no-skip-existing",
        ])
        rep = os.path.join(out_dir, "jello_report.json")
        if os.path.exists(rep):
            sweep[flight] = json.load(open(rep))["records"]
    with open(os.path.join(OUT_ROOT, "sweep_report.json"), "w") as f:
        json.dump(sweep, f, indent=1)
    # compact summary
    print("\nSWEEP SUMMARY", flush=True)
    for flight, recs in sweep.items():
        for r in recs:
            a = r.get("after_rms_dx")
            b = r.get("before_rms_dx")
            print(f"{flight} {r['capture']:04d} {r['status']:<14} "
                  f"dx {('%.1f' % b) if b is not None else 'n/a'}->"
                  f"{('%.1f' % a) if a is not None else 'n/a'} "
                  f"resid={r.get('fit_resid')} bands={r.get('bands_used')}",
                  flush=True)


if __name__ == "__main__":
    main()
