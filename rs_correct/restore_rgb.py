"""Batch rolling-shutter "jello" restoration for Parrot Sequoia RGB JPGs.

For every capture in a Sequoia folder the wavy rolling-shutter RGB (4608x3456)
is measured against the bias-corrected, globally registered global-shutter
mono band (RED/NIR TIF), the per-row displacement signals dx(y), dy(y) are
conditioned, and the RGB is remapped.  Two-pass mode (default) measures the
residual on the pass-1-corrected image and composes both corrections into a
single warp so the original pixels are only resampled once.  Output JPEGs
keep all EXIF/GPS/XMP metadata (spliced from the source JPEG).

Usage:
    python restore_rgb.py                          # full folder, 2-pass, 3 workers
    python restore_rgb.py --select 6,7,10 --jobs 1 # a few captures, sequential
    python restore_rgb.py --passes 1 --limit 20

Report:  <out-dir>/jello_report.json   (+ incremental jello_report.jsonl)
Preview: <out-dir>/previews/           (3 worst-wobble before/after crops)

Metric: before/after wobble rms = std of the conditioned dx (and dy) signal;
"after" is measured on the pass-1-corrected image (the pass-2 measurement),
so with --passes 2 the delivered image is still one step better than the
reported "after" number.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import dataset_index
import direct_correct
import jpeg_meta
import measure_wobble
import xband

DEFAULT_DATA = (r"D:\OneDrive_Emory\OneDrive - Emory"
                r"\EC-ENV Next Gen LSM Ethiopia - General"
                r"\Drone Data Jigjiga with Beka\clustr16_raw data"
                r"\1781960332355_remote")
DEFAULT_OUT = os.path.abspath(os.path.join(_HERE, "..", "restored_rgb2"))

# measurement block parameters of the validated pipeline (dense grid feeding
# the per-row 3-DOF rotation fit)
BLOCK_H, BLOCK_W, STEP_Y, STEP_X = 24, 256, 8, 64
SEARCH_P1, SEARCH_P2, MIN_SCORE = 24, 10, 0.35

_BIAS = None  # per-worker cache (set by _init_worker / lazily)


def _init_worker():
    global _BIAS
    _BIAS = measure_wobble.load_bias()


def _get_bias():
    global _BIAS
    if _BIAS is None:
        _BIAS = measure_wobble.load_bias()
    return _BIAS


def _condition(m: dict, height: int, p: dict):
    """Conditioned dense (dx[H], dy[H]) signals for one measurement dict."""
    kw = dict(trend_cutoff_rows=p["trend_cutoff"], noise_sigma_rows=p["noise_sigma"],
              max_gap_rows=160.0, gain=p["gain"], block_h=BLOCK_H,
              mad_meas=m["mad"], mad_thresh=p["mad_thresh"], max_shift=p["max_shift"])
    dx, _ = direct_correct.condition_signal(m["y"], m["dx"], height, **kw)
    dy, _ = direct_correct.condition_signal(m["y"], m["dy"], height, **kw)
    return dx, dy


def _condition_delta(m: dict, height: int, p: dict):
    """Per-row 3-DOF rotation fit + conditioning -> dense delta[H,3] (rad).

    Returns (delta, quality) where quality = (median fit residual px,
    fraction of rows with residual below the MAD threshold)."""
    rot = measure_wobble.fit_row_rotations(m)
    if len(rot["y"]) < 10:
        raise RuntimeError(f"too few rows for rotation fit: {len(rot['y'])}")
    F = measure_wobble.F_PX
    delta = np.zeros((height, 3))
    kw = dict(trend_cutoff_rows=p["trend_cutoff"], noise_sigma_rows=p["noise_sigma"],
              max_gap_rows=160.0, gain=p["gain"], block_h=BLOCK_H,
              mad_meas=rot["resid"], mad_thresh=p["mad_thresh"],
              max_shift=p["max_shift"] * 1.4)
    for a in range(3):
        s, _ = direct_correct.condition_signal(rot["y"], rot["delta"][:, a] * F,
                                               height, **kw)
        delta[:, a] = s / F
    quality = (float(np.median(rot["resid"])),
               float(np.mean(rot["resid"] < p["mad_thresh"])))
    return delta, quality


def _compose_maps(shape, dx1, dy1, dx2, dy2):
    """Compose pass-1 + pass-2 per-row corrections into ONE remap.

    (dx1, dy1): conditioned pass-1 signals (original image rows).
    (dx2, dy2): conditioned signals measured on the pass-1-corrected image
                (zeros for single-pass).
    """
    H0, W0 = shape[:2]
    rows = np.arange(H0, dtype=float)
    yq2 = rows.copy()
    for _ in range(3):
        yq2 = rows + np.interp(np.clip(yq2, 0, H0 - 1), rows, dy2)
    dx2q = np.interp(np.clip(yq2, 0, H0 - 1), rows, dx2)
    yq1 = yq2.copy()
    for _ in range(3):
        yq1 = yq2 + np.interp(np.clip(yq1, 0, H0 - 1), rows, dy1)
    dx1q = np.interp(np.clip(yq1, 0, H0 - 1), rows, dx1)
    dx_tot = dx1q + dx2q
    dy_tot = yq1 - rows
    # dx_tot/dy_tot are fully resolved per-output-row sampling offsets:
    map_y = np.repeat((rows + dy_tot).astype(np.float32)[:, None], W0, axis=1)
    map_x = (np.arange(W0, dtype=np.float32)[None, :]
             + dx_tot.astype(np.float32)[:, None])
    return map_x, map_y


def process_capture(task):
    """Worker: measure -> condition -> correct -> save. Returns a record dict."""
    num, rgb_path, band_paths, out_path, p = task
    rec = dict(capture=num, rgb=os.path.basename(rgb_path),
               bands=sorted(band_paths), out=out_path, status="ok",
               reason="")
    t0 = time.time()
    try:
        if p["skip_existing"] and os.path.exists(out_path):
            rec["status"] = "skipped"
            rec["reason"] = "output exists"
            rec["elapsed_s"] = round(time.time() - t0, 1)
            return rec

        import cv2
        rgb = cv2.imread(rgb_path, cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
        if rgb is None:
            raise IOError(rgb_path)
        monos, biases = {}, {}
        for band, tp in band_paths.items():
            try:
                monos[band] = xband.load_pair(rgb_path, tp)[1]
                biases[band] = measure_wobble.load_bias_band(
                    band, grids_dir=p.get("grids_dir"))
            except IOError:
                continue
        if not monos:
            raise RuntimeError("no mono band file readable")
        H0 = rgb.shape[0]

        F, PP = measure_wobble.F_PX, measure_wobble.PP_PX

        # ---- pass 1: RED-only first (cleanest reference); escalate to pooled
        # multi-band only when the quality gate rejects the RED-only fit.
        mkw = dict(block_h=BLOCK_H, block_w=BLOCK_W, step_y=STEP_Y,
                   step_x=STEP_X, search=SEARCH_P1, min_score=MIN_SCORE)

        def _fit(m):
            if len(m["y"]) < 10:
                raise RuntimeError(f"too few measured rows: {len(m['y'])}")
            return _condition_delta(m, H0, p)

        m1 = delta1 = None
        med_resid, frac_good = 99.0, 0.0
        tiers = []
        if "RED" in monos:
            tiers.append({"RED": monos["RED"]})
        if len(monos) > 1:
            tiers.append(monos)
        for tier in tiers:
            try:
                m_try = measure_wobble.measure_multi(
                    rgb, {b: monos[b] for b in tier}, biases, **mkw)
                d_try, (mr, fg) = _fit(m_try)
            except RuntimeError:
                continue
            m1, delta1, med_resid, frac_good = m_try, d_try, mr, fg
            rec["bands_used"] = sorted(tier)
            if med_resid <= 5.0 and frac_good >= 0.4:
                break  # tier is trustworthy; no escalation needed
        if m1 is None:
            # unmeasurable scene (e.g. wind-blown vegetation only): do no harm
            import shutil
            shutil.copy2(rgb_path, out_path)
            rec["status"] = "unmeasurable"
            rec["reason"] = "no tier produced a usable fit: original copied"
            rec["elapsed_s"] = round(time.time() - t0, 1)
            return rec
        dx1, dy1 = _condition(m1, H0, p)  # translation view, for metrics

        rec.update(
            before_rms_dx=float(np.std(dx1)), before_rms_dy=float(np.std(dy1)),
            ninl=int(m1["ninl"]), reg_rms=float(m1["reg_rms"]),
            n_rows_p1=int(len(m1["y"])),
            median_mad=float(np.median(m1["mad"])) if len(m1["mad"]) else None,
            fit_resid=round(med_resid, 2), fit_frac_good=round(frac_good, 2),
            peak_row=int(np.argmax(np.abs(dx1))),
        )

        # ---- do-no-harm gates: ship the ORIGINAL image unchanged unless the
        # measured wobble clearly exceeds the measurement noise (SNR), the
        # per-row fits are trustworthy, and the correction is worth applying.
        corr_size = float(max(np.std(dx1), np.std(dy1)))
        med_mad = float(np.median(m1["mad"])) if len(m1["mad"]) else 99.0
        snr = corr_size / max(med_mad, 0.3)
        rec["snr"] = round(snr, 2)
        rec["ambig_frac"] = round(float(m1.get("ambig_frac", 0.0)), 3)
        if snr < p["min_snr"]:
            import shutil
            shutil.copy2(rgb_path, out_path)
            rec["status"] = "low_snr"
            rec["reason"] = (f"wobble {corr_size:.1f}px vs measurement noise "
                             f"{med_mad:.1f}px (SNR {snr:.2f} < {p['min_snr']}):"
                             f" original copied unchanged")
            rec["after_rms_dx"] = rec["before_rms_dx"]
            rec["after_rms_dy"] = rec["before_rms_dy"]
            rec["elapsed_s"] = round(time.time() - t0, 1)
            return rec
        if med_resid > 5.0 or frac_good < 0.4:
            import shutil
            shutil.copy2(rgb_path, out_path)
            rec["status"] = "low_confidence"
            rec["reason"] = (f"fit residual {med_resid:.1f}px, frac_good "
                             f"{frac_good:.2f}: original copied unchanged")
            rec["after_rms_dx"] = rec["before_rms_dx"]
            rec["after_rms_dy"] = rec["before_rms_dy"]
            rec["elapsed_s"] = round(time.time() - t0, 1)
            return rec
        if corr_size < 0.8:
            import shutil
            shutil.copy2(rgb_path, out_path)
            rec["status"] = "no_wobble"
            rec["reason"] = f"correction {corr_size:.2f}px rms: not worth warping"
            rec["after_rms_dx"] = rec["before_rms_dx"]
            rec["after_rms_dy"] = rec["before_rms_dy"]
            rec["elapsed_s"] = round(time.time() - t0, 1)
            return rec

        # ---- pass 2: measure residual on the pass-1-corrected image, using
        # the same band tier that pass 1 settled on
        tier_bands = rec.get("bands_used", sorted(monos))
        mx1, my1 = direct_correct.build_remap_delta(rgb.shape, delta1, F, PP)
        corr1 = direct_correct.correct_image(rgb, mx1, my1)
        mkw2 = dict(mkw, search=SEARCH_P2)
        final = corr1
        try:
            m2 = measure_wobble.measure_multi(
                corr1, {b: monos[b] for b in tier_bands}, biases,
                H_fulls=m1["H_bands"], **mkw2)
        except RuntimeError:
            m2 = None
        if m2 is not None and len(m2["y"]) >= 30:
            adx, ady = _condition(m2, H0, p)
            rec["n_rows_p2"] = int(len(m2["y"]))
            rec["after_rms_dx"] = float(np.std(adx))
            rec["after_rms_dy"] = float(np.std(ady))
            if p["passes"] >= 2:
                try:
                    delta2, (med_resid2, frac_good2) = _condition_delta(m2, H0, p)
                except RuntimeError:
                    delta2, med_resid2 = None, 99.0
                if delta2 is not None and med_resid2 <= 5.0 and frac_good2 >= 0.4:
                    mx2, my2 = direct_correct.build_remap_delta(rgb.shape, delta2,
                                                                F, PP)
                    # compose both passes into ONE warp of the original pixels
                    mx, my = direct_correct.compose_remaps(mx1, my1, mx2, my2)
                    final = direct_correct.correct_image(rgb, mx, my)
        else:
            rec["after_rms_dx"] = rec["after_rms_dy"] = None
            rec["n_rows_p2"] = 0 if m2 is None else int(len(m2["y"]))

        jpeg_meta.imwrite_with_meta(out_path, final, rgb_path,
                                    quality=p["quality"])
    except Exception as e:  # noqa: BLE001 - record and continue the batch
        rec["status"] = "failed"
        rec["reason"] = f"{type(e).__name__}: {e}"
        rec["trace"] = traceback.format_exc(limit=3)
    rec["elapsed_s"] = round(time.time() - t0, 1)
    return rec


def build_previews(records: list, out_dir: str, n: int = 3,
                   panel_w: int = 700, panel_h: int = 1000):
    """Side-by-side before/after full-res crops of the worst-wobble captures."""
    import cv2

    ok = [r for r in records if r["status"] == "ok"
          and r.get("before_rms_dx") is not None]
    ok.sort(key=lambda r: r["before_rms_dx"], reverse=True)
    pv_dir = os.path.join(out_dir, "previews")
    os.makedirs(pv_dir, exist_ok=True)
    made = []
    for r in ok[:n]:
        try:
            before = cv2.imread(r["src_rgb_path"],
                                cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
            after = cv2.imread(r["out"],
                               cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
            if before is None or after is None:
                continue
            Hh, Ww = before.shape[:2]
            yc = int(r.get("peak_row", Hh // 2))
            y0 = int(np.clip(yc - panel_h // 2, 0, max(Hh - panel_h, 0)))
            x0 = max((Ww - panel_w) // 2, 0)
            crops = []
            for img, label in ((before, "BEFORE"), (after, "AFTER")):
                c = img[y0:y0 + panel_h, x0:x0 + panel_w].copy()
                cv2.rectangle(c, (0, 0), (c.shape[1] - 1, 34), (0, 0, 0), -1)
                after = r.get("after_rms_dx")
                cv2.putText(c, f"{label}  cap {r['capture']:04d}  "
                            f"rms dx {r['before_rms_dx']:.2f}->"
                            f"{'n/a' if after is None else format(after, '.2f')} px",
                            (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (255, 255, 255), 1, cv2.LINE_AA)
                crops.append(c)
            panel = cv2.hconcat(crops)
            out_p = os.path.join(pv_dir, f"preview_{r['capture']:04d}.jpg")
            cv2.imwrite(out_p, panel, [cv2.IMWRITE_JPEG_QUALITY, 92])
            made.append(out_p)
        except Exception as e:  # noqa: BLE001
            print(f"preview for capture {r['capture']} failed: {e}", flush=True)
    return made


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Batch Sequoia RGB rolling-shutter jello restoration "
                    "(guided by the global-shutter mono band).")
    ap.add_argument("--data-dir", default=DEFAULT_DATA)
    ap.add_argument("--out-dir", default=DEFAULT_OUT)
    ap.add_argument("--bands", default="RED,GRE,REG",
                    help="comma-separated global-shutter reference bands")
    ap.add_argument("--passes", type=int, choices=(1, 2), default=2)
    ap.add_argument("--select", default="",
                    help="comma-separated capture numbers, e.g. 5,9,100")
    ap.add_argument("--limit", type=int, default=0, help="process first N only")
    ap.add_argument("--jobs", type=int, default=3,
                    help="worker processes (~1 GB RAM each)")
    ap.add_argument("--quality", type=int, default=95)
    ap.add_argument("--trend-cutoff", type=float, default=500.0)
    ap.add_argument("--noise-sigma", type=float, default=5.0)
    ap.add_argument("--gain", type=float, default=1.0)
    ap.add_argument("--max-shift", type=float, default=30.0)
    ap.add_argument("--mad-thresh", type=float, default=6.0)
    ap.add_argument("--min-snr", type=float, default=1.2,
                    help="minimum wobble/measurement-noise ratio to warp; "
                         "below it the original is copied unchanged")
    ap.add_argument("--grids-dir", default=None,
                    help="directory with bias_field*.npz for THIS flight "
                         "(build with build_bias.py; default: the bundled "
                         "clustr16/1781960332355 fields)")
    ap.add_argument("--skip-existing", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="skip captures whose output JPG already exists")
    args = ap.parse_args(argv)

    params = dict(passes=args.passes, quality=args.quality,
                  trend_cutoff=args.trend_cutoff, noise_sigma=args.noise_sigma,
                  gain=args.gain, max_shift=args.max_shift,
                  mad_thresh=args.mad_thresh, min_snr=args.min_snr,
                  grids_dir=args.grids_dir,
                  skip_existing=args.skip_existing)

    bands = [b.strip().upper() for b in args.bands.split(",") if b.strip()]
    caps = dataset_index.index_captures(args.data_dir)
    pairs = []
    for num in sorted(caps):
        files = caps[num]
        if "RGB" not in files:
            continue
        band_paths = {b: files[b] for b in bands if b in files}
        if band_paths:
            pairs.append((num, files["RGB"], band_paths))
    if args.select.strip():
        want = {int(t) for t in args.select.split(",") if t.strip()}
        pairs = [p for p in pairs if p[0] in want]
        missing = want - {p[0] for p in pairs}
        if missing:
            print(f"WARNING: captures not found: {sorted(missing)}", flush=True)
    if args.limit:
        pairs = pairs[:args.limit]
    if not pairs:
        print("No captures to process.", flush=True)
        return 1

    os.makedirs(args.out_dir, exist_ok=True)
    tasks = []
    for num, rgb_path, band_paths in pairs:
        out_path = os.path.join(args.out_dir, os.path.basename(rgb_path))
        tasks.append((num, rgb_path, band_paths, out_path, params))
    src_by_cap = {t[0]: t[1] for t in tasks}

    print(f"restore_rgb: {len(tasks)} captures | bands={bands} "
          f"passes={args.passes} jobs={args.jobs} -> {args.out_dir}", flush=True)

    jsonl_path = os.path.join(args.out_dir, "jello_report.jsonl")
    records = []
    t_start = time.time()

    def _log(rec, i):
        rec["src_rgb_path"] = src_by_cap.get(rec["capture"], "")
        records.append(rec)
        with open(jsonl_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        def _f(v):
            return "n/a" if v is None else f"{v:.1f}"
        if rec["status"] == "ok":
            msg = (f"dx {_f(rec.get('before_rms_dx'))}->{_f(rec.get('after_rms_dx'))} "
                   f"dy {_f(rec.get('before_rms_dy'))}->{_f(rec.get('after_rms_dy'))}")
        else:
            msg = rec["reason"]
        print(f"[{i}/{len(tasks)}] {rec['capture']:04d} {rec['status']} "
              f"{msg} ({rec['elapsed_s']:.0f}s)", flush=True)

    if args.jobs <= 1:
        _init_worker()
        for i, t in enumerate(tasks, 1):
            _log(process_capture(t), i)
    else:
        import multiprocessing as mp
        with mp.Pool(args.jobs, initializer=_init_worker) as pool:
            for i, rec in enumerate(
                    pool.imap_unordered(process_capture, tasks), 1):
                _log(rec, i)

    # ---- summary + report
    ok = [r for r in records if r["status"] == "ok"]
    failed = [r for r in records if r["status"] == "failed"]
    skipped = [r for r in records if r["status"] == "skipped"]

    def _stats(key):
        v = [r[key] for r in ok if r.get(key) is not None]
        return (dict(mean=float(np.mean(v)), median=float(np.median(v)))
                if v else dict(mean=None, median=None))

    summary = dict(
        n_total=len(records), n_ok=len(ok), n_failed=len(failed),
        n_skipped=len(skipped),
        before_rms_dx=_stats("before_rms_dx"),
        after_rms_dx=_stats("after_rms_dx"),
        before_rms_dy=_stats("before_rms_dy"),
        after_rms_dy=_stats("after_rms_dy"),
        elapsed_total_s=round(time.time() - t_start, 1),
    )
    report = dict(
        parameters=dict(vars(args), block_h=BLOCK_H, block_w=BLOCK_W,
                        step_y=STEP_Y, step_x=STEP_X, search_p1=SEARCH_P1,
                        search_p2=SEARCH_P2, min_score=MIN_SCORE),
        summary=summary, records=records)
    report_path = os.path.join(args.out_dir, "jello_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)

    previews = build_previews(records, args.out_dir)

    print("\n cap  status   dx rms      dy rms     rows  ninl   s", flush=True)
    for r in sorted(records, key=lambda r: r["capture"]):
        if r["status"] == "ok" and r.get("after_rms_dx") is not None:
            print(f"{r['capture']:5d}  {r['status']:<7} "
                  f"{r['before_rms_dx']:5.2f}->{r['after_rms_dx']:4.2f} "
                  f"{r['before_rms_dy']:5.2f}->{r['after_rms_dy']:4.2f} "
                  f"{r['n_rows_p1']:5d} {r['ninl']:5d} "
                  f"{r['elapsed_s']:5.0f}", flush=True)
        else:
            print(f"{r['capture']:5d}  {r['status']:<7} {r.get('reason','')}",
                  flush=True)
    bdx, adx = summary["before_rms_dx"], summary["after_rms_dx"]
    print(f"\nOK {len(ok)}/{len(records)} (failed {len(failed)}, skipped "
          f"{len(skipped)}) | dx rms mean {bdx['mean'] if bdx['mean'] is None else round(bdx['mean'], 2)}"
          f"->{adx['mean'] if adx['mean'] is None else round(adx['mean'], 2)} px | "
          f"report: {report_path} | previews: {len(previews)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
