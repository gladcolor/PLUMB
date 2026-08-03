"""Batch launcher: chain-median restoration over ALL cluster13 captures.
Runs chain_correct_core (script mode) as subprocesses, N parallel, resumable.

    python batch_chain.py [--jobs 4] [--limit N]
Output: jello_restore/cluster13_chain_restored/<flight>/<original name>
Log:    jello_restore/cluster13_chain_restored/batch_log.jsonl
"""
import argparse, glob, json, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from dataset_index import index_captures

CORE = os.path.join(os.path.dirname(_HERE), "rs_correct", "chain_correct_core.py")
DEFAULT_ROOT = (r"D:\OneDrive_Emory\OneDrive - Emory"
                r"\EC-ENV Next Gen LSM Ethiopia - General\Drone Data Jigjiga with Beka"
                r"\cluster13_raw data\cluster13_raw data")

ap = argparse.ArgumentParser()
ap.add_argument("--jobs", type=int, default=8)
ap.add_argument("--cv-threads", type=int, default=3)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--root", default=DEFAULT_ROOT, help="raw cluster dir containing *_remote flights")
ap.add_argument("--out", default=os.path.join(os.path.dirname(_HERE), "cluster13_chain_restored"))
ap.add_argument("--loftr-rescue", action="store_true",
                help="enable LoFTR registration fallback for degenerate RED homographies")
a = ap.parse_args()

ROOT, OUT = a.root, a.out
ENV = dict(os.environ, CV_THREADS=str(a.cv_threads))
if a.loftr_rescue:
    ENV["LOFTR_RESCUE"] = "1"

tasks = []
for flight in sorted(glob.glob(os.path.join(ROOT, "*_remote"))):
    fname = os.path.basename(flight)
    odir = os.path.join(OUT, fname)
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
    tasks = tasks[:a.limit]
print(f"{len(tasks)} captures to process, jobs={a.jobs}", flush=True)
log_path = os.path.join(OUT, "batch_log.jsonl")

def run(task):
    flight, num, out_jpg = task
    t0 = time.time()
    r = subprocess.run([sys.executable, CORE, flight, str(num),
                        f"b{num:04d}", out_jpg],
                       capture_output=True, text=True, timeout=900, env=ENV)
    ok = os.path.exists(out_jpg)
    rec = {"flight": os.path.basename(flight), "capture": num, "ok": ok,
           "secs": round(time.time()-t0, 1)}
    if not ok:
        rec["err"] = (r.stdout[-300:] + r.stderr[-300:]).replace("\n", " | ")
    with open(log_path, "a") as f:
        f.write(json.dumps(rec) + "\n")
    return rec

done = 0
with ThreadPoolExecutor(max_workers=a.jobs) as ex:
    for rec in ex.map(run, tasks):
        done += 1
        print(f"[{done}/{len(tasks)}] {rec['flight']}/{rec['capture']:04d} "
              f"{'ok' if rec['ok'] else 'FAIL'} ({rec['secs']}s)", flush=True)
print("BATCH DONE", flush=True)
