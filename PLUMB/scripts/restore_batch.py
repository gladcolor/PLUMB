"""Restore every capture of a campaign, in parallel, resumably, crash-isolated.

    python scripts/restore_batch.py --root <dir with */_remote flights> --out <dir>
                                    [--jobs 8] [--cv-threads 3] [--timeout 900]
                                    [--loftr-rescue] [--report] [--limit N]

Each flight folder is mirrored under --out; captures whose output already exists
are skipped, so an interrupted run resumes where it stopped. A JSONL log (one
line per capture) is written next to the outputs.

Robustness: every capture runs in its OWN short-lived subprocess
(scripts/restore_one.py) under a per-capture --timeout. A capture that hangs is
killed and recorded as a failure; a native crash (e.g. an OpenCV/torch segfault)
stays isolated to that capture and the batch keeps going. Success is judged by
the output file existing, so partial progress is never lost.

Tuning note (28-core reference workstation): 8 workers x 3 OpenCV threads was
fastest; oversubscription (16x2) was 1.7x SLOWER. Start from --jobs 8.
"""
import argparse
import glob
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, ".."))
from plumb.dataset import index_captures  # noqa: E402

RESTORE_ONE = os.path.join(_HERE, "restore_one.py")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--cv-threads", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=900,
                    help="per-capture wall-clock limit in seconds; a hung capture is killed")
    ap.add_argument("--loftr-rescue", action="store_true",
                    help="enable the LoFTR fallback for degenerate RED homographies (needs torch+kornia)")
    ap.add_argument("--report", action="store_true",
                    help="also write a QC report (report_NNNN/) next to each restored capture")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    env = dict(os.environ, CV_THREADS=str(a.cv_threads))
    if a.loftr_rescue:
        env["LOFTR_RESCUE"] = "1"

    tasks = []
    for flight in sorted(glob.glob(os.path.join(a.root, "*_remote"))):
        odir = os.path.join(a.out, os.path.basename(flight))
        os.makedirs(odir, exist_ok=True)
        caps = index_captures(flight)
        for num in sorted(caps):
            files = caps[num]
            if "RGB" not in files or "RED" not in files:
                continue
            out_jpg = os.path.join(odir, os.path.basename(files["RGB"]))
            if os.path.exists(out_jpg):
                continue
            tasks.append((flight, num, out_jpg))
    if a.limit:
        tasks = tasks[: a.limit]
    print(f"{len(tasks)} captures to process, jobs={a.jobs}", flush=True)

    log_path = os.path.join(a.out, "batch_log.jsonl")

    def run_one(task):
        flight, num, out_jpg = task
        t0 = time.time()
        err = None
        cmd = [sys.executable, RESTORE_ONE, flight, str(num), out_jpg]
        if a.report:
            cmd.append(os.path.join(os.path.dirname(out_jpg), f"report_{num:04d}"))
        try:
            r = subprocess.run(cmd, capture_output=True, text=True,
                               timeout=a.timeout, env=env)
            if not os.path.exists(out_jpg):        # native crash / non-zero exit
                err = (r.stdout[-300:] + r.stderr[-300:]).replace("\n", " | ")
        except subprocess.TimeoutExpired:
            err = f"timeout after {a.timeout}s"
        ok = os.path.exists(out_jpg)
        rec = {"flight": os.path.basename(flight), "capture": num, "ok": ok,
               "secs": round(time.time() - t0, 1)}
        if not ok:
            rec["error"] = err
        return rec

    done = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=a.jobs) as ex, open(log_path, "a") as log:
        for rec in ex.map(run_one, tasks):
            log.write(json.dumps(rec) + "\n")
            log.flush()
            done += 1
            if not rec["ok"]:
                print(f"  FAIL {rec['flight']}/{rec['capture']:04d}: {str(rec.get('error'))[:120]}", flush=True)
            if done % 25 == 0:
                rate = done / max(time.time() - t0, 1) * 60
                print(f"{done}/{len(tasks)}  ({rate:.2f} captures/min)", flush=True)

    if a.report:                              # campaign cover page over all reports
        from plumb import report as _report
        _report.build_index(a.out)
    print("done.")


if __name__ == "__main__":
    main()
