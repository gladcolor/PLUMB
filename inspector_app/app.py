"""Jello inspector app: pick 1-2 captures, view before/after, gyro vibration
(amplified path + exposure sweeps), and intermediate results (band-reference
SIFT matches, detected edge chains, per-row signal).

Run (geo env):  python app.py   ->  http://127.0.0.1:5062
Heavy intermediates are computed on first request and cached in cache/.
"""
import base64
import io
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, request, send_file, send_from_directory

HERE = Path(__file__).resolve().parent
JR = HERE.parent
sys.path.insert(0, str(JR / "rs_correct"))
sys.path.insert(0, str(JR / "PLUMB"))
import measure_wobble as mw
import edge_measure as em
from plumb.gyro import parse_rgb_meta
from PIL import Image as PILImage

cv2.setNumThreads(4)
app = Flask(__name__)
CACHE = HERE / "cache"
CACHE.mkdir(exist_ok=True)

RAW = {
    "c11": Path(r"D:/OneDrive_Emory/OneDrive - Emory/EC-ENV Next Gen LSM Ethiopia - General"
                r"/Drone Data Jigjiga with Beka/cluster11_raw data"),
    "c13": Path(r"D:/OneDrive_Emory/OneDrive - Emory/EC-ENV Next Gen LSM Ethiopia - General"
                r"/Drone Data Jigjiga with Beka/cluster13_raw data/cluster13_raw data"),
    "c16": Path(r"D:/OneDrive_Emory/OneDrive - Emory/EC-ENV Next Gen LSM Ethiopia - General"
                r"/Drone Data Jigjiga with Beka/clustr16_raw data"),
    # edge-evidence variant test restores (fork PLUMB_EDGE=...); same raw as c11
    "c11T": Path(r"D:/OneDrive_Emory/OneDrive - Emory/EC-ENV Next Gen LSM Ethiopia - General"
                 r"/Drone Data Jigjiga with Beka/cluster11_raw data"),
    "c11M": Path(r"D:/OneDrive_Emory/OneDrive - Emory/EC-ENV Next Gen LSM Ethiopia - General"
                 r"/Drone Data Jigjiga with Beka/cluster11_raw data"),
    "c11E": Path(r"D:/OneDrive_Emory/OneDrive - Emory/EC-ENV Next Gen LSM Ethiopia - General"
                 r"/Drone Data Jigjiga with Beka/cluster11_raw data"),
}
REST = {"c11": Path(r"D:/OneDrive_Emory/OneDrive - Emory/EC-ENV Next Gen LSM Ethiopia - General"
                    r"/Drone Data Jigjiga with Beka/Restored_RGB_images/cluster11_chain_restored"),
        "c13": JR / "cluster13_chain_restored", "c16": JR / "cluster16_chain_restored",
        "c11T": Path(r"D:/OneDrive_Emory/OneDrive - Emory/EC-ENV Next Gen LSM Ethiopia - General"
                     r"/Drone Data Jigjiga with Beka/Restored_RGB_images/cluster11-TEED_chain_restored"),
        "c11M": Path(r"D:/OneDrive_Emory/OneDrive - Emory/EC-ENV Next Gen LSM Ethiopia - General"
                     r"/Drone Data Jigjiga with Beka/Restored_RGB_images/cluster11-MUGE_chain_restored"),
        "c11E": Path(r"D:/OneDrive_Emory/OneDrive - Emory/EC-ENV Next Gen LSM Ethiopia - General"
                     r"/Drone Data Jigjiga with Beka/Restored_RGB_images/cluster11-ENSEMBLE_chain_restored")}

F, PP = mw.F_PX, mw.PP_PX
K = np.array([[F, 0, PP[0]], [0, F, PP[1]], [0, 0, 1]])
DIST = np.array([0.187579625, -0.498057261, -0.000493436, -0.000061412, 0.41191994])
IGN = cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR
H0, W0 = 3456, 4608
fr_, cxr, cyr, a3, a5 = 952.2, 657.97, 470.90, 0.008435, -0.144486

_maps = None
def band_maps():
    global _maps
    if _maps is None:
        us, vs = np.meshgrid(np.arange(W0, dtype=np.float64), np.arange(H0, dtype=np.float64))
        x = (us - PP[0]) / F; y = (vs - PP[1]) / F
        rad = np.sqrt(x*x + y*y); th = np.arctan(rad)
        rf = fr_*(th + a3*th**3 + a5*th**5)
        fac = np.where(rad > 1e-9, rf/(rad*F), fr_/F)
        _maps = ((cxr - x*F*fac).astype(np.float32), (cyr - y*F*fac).astype(np.float32))
    return _maps


def jpeg_response(bgr, q=88):
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, q])
    return send_file(io.BytesIO(buf.tobytes()), mimetype="image/jpeg")


@app.get("/")
def index():
    return send_from_directory(HERE, "index.html")


@app.get("/api/tree")
def tree():
    out = {}
    for cl, root in REST.items():
        out[cl] = {}
        for fl in sorted(p.name for p in root.iterdir() if p.is_dir()):
            out[cl][fl] = sorted(p.name for p in (root / fl).glob("*_RGB.JPG"))
    return jsonify(out)


@app.get("/api/img")
def img():
    cl, fl, name = request.args["cl"], request.args["fl"], request.args["name"]
    kind = request.args.get("kind", "raw")
    scale = float(request.args.get("scale", 0.35))
    cp = CACHE / f"{cl}_{fl}_{name}_{kind}_{scale:g}.jpg"
    if not cp.exists():
        if kind == "rest":
            im = cv2.imread(str(REST[cl] / fl / name), IGN)
        else:
            im = cv2.undistort(cv2.imread(str(RAW[cl] / fl / name), IGN), K, DIST)
        im = cv2.rotate(im, cv2.ROTATE_180)
        if scale < 0.999:
            im = cv2.resize(im, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(cp), im, [cv2.IMWRITE_JPEG_QUALITY, 90])
    return send_file(cp, mimetype="image/jpeg")


@app.get("/api/gyro")
def gyro():
    cl, fl, name = request.args["cl"], request.args["fl"], request.args["name"]
    m = parse_rgb_meta(str(RAW[cl] / fl / name))
    t = (m.imu_t_us - m.imu_t_us[0]) * 1e-6
    w = m.imu_w - m.imu_w.mean(0)
    try:
        ex = PILImage.open(str(RAW[cl] / fl / name))._getexif()
        exp_s = float(ex.get(33434, 0))
    except Exception:
        exp_s = 0.0
    exp_ms = exp_s * 1e3
    exp_inv = int(round(1.0 / exp_s)) if exp_s > 0 else 0
    dt = float(np.median(np.diff(t)))
    px = np.cumsum(w, 0) * dt * F
    px -= px.mean(0)
    freqs = np.fft.rfftfreq(len(t), d=dt)
    A = np.abs(np.fft.rfft(w, axis=0)) * 2 / len(t)
    sel = freqs <= 500
    # band-integrated displacement: vibration is phase-wandering, so energy is
    # spread over many FFT lines -- single-line amplitude understates the total
    Wf = np.fft.rfft(w, axis=0)
    hp = freqs >= 50
    Pf = np.where(hp[:, None], Wf, 0) / (2j*np.pi*np.maximum(freqs, 1e-9))[:, None]
    vib = np.fft.irfft(Pf, n=len(t), axis=0) * F
    return jsonify(dict(t_ms=(t*1e3).round(2).tolist(),
                        vib_rms=round(float(vib[:, 0].std()), 2),
                        vib_p2p=round(float(np.ptp(vib[:, 0])), 1),
                        path_p2p=round(float(np.ptp(px[:, 0])), 1),
                        w=[w[:, i].round(3).tolist() for i in range(3)],
                        px_x=px[:, 0].round(2).tolist(), px_y=px[:, 2].round(2).tolist(),
                        exp_ms=round(exp_ms, 2), exp_inv=exp_inv, dt_ms=round(dt*1e3, 3),
                        spec_f=freqs[sel].round(1).tolist(),
                        spec_a=[A[sel, i].round(4).tolist() for i in range(3)]))


def compute_intermediates(cl, fl, name):
    """RED-band reference + SIFT matches + edge chains + per-row signal."""
    base = CACHE / f"{cl}_{fl}_{name}"
    if (base.with_suffix(".done4")).exists():   # v4: + sobel matching panel
        return
    files_rgb = RAW[cl] / fl / name
    red = files_rgb.with_name(name.replace("_RGB.JPG", "_RED.TIF"))
    und = cv2.undistort(cv2.imread(str(files_rgb), IGN), K, DIST)
    m16 = cv2.imread(str(red), cv2.IMREAD_UNCHANGED)
    lo, hi = np.percentile(m16, (1, 99.5))
    mono = (np.clip((m16.astype(np.float32)-lo)/max(hi-lo, 1), 0, 1)*255).astype(np.uint8)
    mapx, mapy = band_maps()
    ref0 = cv2.remap(mono, mapx, mapy, cv2.INTER_CUBIC)
    val0 = (cv2.remap(np.full_like(mono, 255), mapx, mapy, cv2.INTER_NEAREST) > 128)
    sift = cv2.SIFT_create(nfeatures=14000, contrastThreshold=0.02)
    r_s = cv2.resize(ref0, None, fx=0.5, fy=0.5)
    g_s = cv2.resize(und[:, :, 2], None, fx=0.5, fy=0.5)
    k1, d1 = sift.detectAndCompute(r_s, None)
    k2, d2 = sift.detectAndCompute(g_s, None)
    mts = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [g for g, b in mts if g.distance < 0.82*b.distance]
    p1 = np.float32([k1[t.queryIdx].pt for t in good])*2
    p2 = np.float32([k2[t.trainIdx].pt for t in good])*2
    Hb, mk = cv2.findHomography(p1, p2, cv2.RANSAC, 4.0)
    from plumb.pipeline import h_sane, loftr_rescue
    if not h_sane(Hb):        # degenerate (aliased) SIFT H -> LoFTR rescue
        os.environ["LOFTR_RESCUE"] = "1"
        r = loftr_rescue(cv2.cvtColor(und, cv2.COLOR_BGR2GRAY), ref0)
        if r is not None:
            Hb = r[0]
    inl = mk.ravel().astype(bool)
    # panel 1: match lines (inliers green, outliers red), downscaled
    sel = [g for g, i in zip(good, inl) if i][:120]
    vis = cv2.drawMatches(r_s, k1, g_s, k2, sel, None,
                          matchColor=(0, 220, 0), singlePointColor=(90, 90, 90),
                          flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    vis = cv2.resize(vis, None, fx=0.45, fy=0.45, interpolation=cv2.INTER_AREA)
    cv2.putText(vis, f"RED band ref -> RGB SIFT matches: {int(inl.sum())} inliers / {len(good)}",
                (10, 26), cv2.FONT_HERSHEY_DUPLEX, 0.75, (0, 255, 255), 2)
    cv2.imwrite(str(base) + "_matches.jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
    # chains
    refb = cv2.warpPerspective(ref0, Hb, (W0, H0))
    vb = cv2.warpPerspective(val0.astype(np.uint8)*255, Hb, (W0, H0)) > 128
    f32 = und.astype(np.int16)
    exg = 2*f32[:, :, 1]-f32[:, :, 2]-f32[:, :, 0]
    veg = cv2.blur((exg > max(20, np.percentile(exg, 60))).astype(np.float32), (31, 31))
    ext = em.chain_detrend(em.edge_samples(und[:, :, 2], refb, vb, search=14, step_y=1,
                                           veg=veg, min_mag_pct=94.0),
                           min_len_rows=40, step_y=1)
    # panel 1b: side-by-side |Sobel_x| with the accepted correspondences
    ga = cv2.Sobel(cv2.GaussianBlur(und[:, :, 2].astype(np.float32), (0, 0), 1.6),
                   cv2.CV_32F, 1, 0, ksize=3)
    gb2 = cv2.Sobel(cv2.GaussianBlur(refb.astype(np.float32), (0, 0), 1.6),
                    cv2.CV_32F, 1, 0, ksize=3)
    def _n8(g):
        m = np.abs(g)
        return np.clip(m/max(np.percentile(m[vb], 99), 1e-6)*255, 0, 255).astype(np.uint8)
    pa = cv2.cvtColor(_n8(ga), cv2.COLOR_GRAY2BGR)
    pb = cv2.cvtColor(_n8(gb2), cv2.COLOR_GRAY2BGR)
    for yy, blk in ext.items():
        ry = int(yy)
        if ry % 2:
            continue
        for du, dv, wgt, xr in blk[:, :4]:
            cv2.circle(pb, (int(xr), ry), 4, (60, 200, 60), -1)          # anchor (ref)
            cv2.circle(pa, (int(xr+du), ry), 4, (255, 160, 40), -1)      # match (RGB)
    pa = cv2.rotate(pa, cv2.ROTATE_180)
    pb = cv2.rotate(pb, cv2.ROTATE_180)
    cv2.putText(pa, "|Sobel_x| RGB red channel + matched positions (blue)",
                (14, 46), cv2.FONT_HERSHEY_DUPLEX, 1.4, (0, 255, 255), 3)
    cv2.putText(pb, "|Sobel_x| warped reference + anchors (green)",
                (14, 46), cv2.FONT_HERSHEY_DUPLEX, 1.4, (0, 255, 255), 3)
    sob = np.hstack([pa, np.full((H0, 12, 3), 255, np.uint8), pb])
    sc = 2200.0/sob.shape[1]
    sob = cv2.resize(sob, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(base) + "_sobel.jpg", sob, [cv2.IMWRITE_JPEG_QUALITY, 88])
    # panel 2: chain samples on image, coloured by du
    ov = und.copy()
    all_du = np.concatenate([b[:, 0] for b in ext.values()]) if ext else np.array([0.0])
    lim = max(2.0, np.percentile(np.abs(all_du), 95))
    for yy, blk in ext.items():
        for du, dv, wgt, x in blk[:, :4]:
            c = np.clip(du/lim, -1, 1)
            col = (0, int(180*(1-abs(c))+40), int(215*max(c, 0))) if c >= 0 else \
                  (int(215*(-c)), int(180*(1-abs(c))+40), 0)
            cv2.circle(ov, (int(x), int(yy)), 3, col, -1)
    ov = cv2.rotate(ov, cv2.ROTATE_180)
    ov = cv2.resize(ov, None, fx=0.35, fy=0.35, interpolation=cv2.INTER_AREA)
    ns = sum(len(b) for b in ext.values())
    cv2.putText(ov, f"edge-chain samples: {ns} on {len(ext)} rows (red=du+, blue=du-)",
                (10, 26), cv2.FONT_HERSHEY_DUPLEX, 0.75, (0, 255, 255), 2)
    cv2.imwrite(str(base) + "_chains.jpg", ov, [cv2.IMWRITE_JPEG_QUALITY, 88])
    # panel 3: per-row du signal - vertical, row axis aligned with the image
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = sorted(ext.keys())
    med = [float(np.median(ext[r][:, 0])) for r in rows]
    disp = [H0 - 1 - r for r in rows]   # viewer orientation (imagery shown 180-rotated)
    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(13, 7.5), sharey=True,
                                   gridspec_kw={"width_ratios": [2.6, 1]})
    ax0.imshow(cv2.cvtColor(ov, cv2.COLOR_BGR2RGB), extent=[0, W0, H0, 0], aspect="auto")
    ax0.set_ylabel("image row (as displayed)"); ax0.set_xticks([])
    ax1.plot(med, disp, ".", ms=2.5, color="#1f77b4")
    ax1.axvline(0, color="k", lw=0.6)
    ax1.set_xlabel("measured du (px)")
    ax1.set_title(f"wobble signal ({len(rows)} rows)")
    ax1.grid(alpha=0.25)
    ax0.set_ylim(H0, 0)
    fig.tight_layout(); fig.savefig(str(base) + "_signal.png", dpi=110)
    plt.close(fig)
    Path(str(base) + "_signal.json").write_text(json.dumps(
        {"rows": [int(r) for r in rows], "du": [round(float(m), 2) for m in med]}))
    (base.with_suffix(".done4")).write_text("ok")


@app.get("/api/signal")
def signal():
    cl, fl, name = request.args["cl"], request.args["fl"], request.args["name"]
    compute_intermediates(cl, fl, name)
    return send_file(CACHE / f"{cl}_{fl}_{name}_signal.json", mimetype="application/json")


def _trace_edge(agx, x0, y0, x1, y1, half=28, ext=90):
    """Robustly follow a wavy straight edge near the user-drawn seed line.

    Per row, take the strongest gradient peak inside a WIDE band around the seed
    line, with the band centre softly anchored to a running trend so it stays on
    one edge across jello wiggles and short occlusions. This tolerates the large
    (20-40 px) lateral excursions the old greedy 2 px/row tracer broke on.
    """
    if y1 < y0:
        x0, y0, x1, y1 = x1, y1, x0, y0
    slope = (x1 - x0) / max(y1 - y0, 1e-6)
    r0, r1 = max(0, int(y0) - ext), min(H0 - 1, int(y1) + ext)
    rows, xs, mags = [], [], []
    prev = None
    for r in range(r0, r1 + 1):
        xline = x0 + slope * (r - y0)
        c = xline if prev is None else 0.55 * xline + 0.45 * prev
        lo, hi = max(0, int(c - half)), min(W0, int(c + half) + 1)
        if hi - lo < 7:
            continue
        w = agx[r, lo:hi]
        pk = int(np.argmax(w))
        if pk in (0, len(w) - 1):
            continue
        den = w[pk - 1] - 2 * w[pk] + w[pk + 1]
        dd = (w[pk - 1] - w[pk + 1]) / (2 * den) if den != 0 else 0.0
        pos = lo + pk + dd
        rows.append(r); xs.append(pos); mags.append(float(w[pk]))
        prev = 0.5 * prev + 0.5 * pos if prev is not None else pos
    if len(rows) < 20:
        return None
    rows = np.array(rows); xs = np.array(xs); mags = np.array(mags)
    thr = max(12.0, 0.30 * np.median(mags))     # drop rows with only a weak edge
    good = mags >= thr
    if good.sum() < 20:
        return None
    return rows[good], xs[good], mags[good]


@app.get("/api/straighten")
def straighten():
    """Manual edge fix: user drags along a wavy straight edge (display coords);
    trace it, fit a robust line, invert the residual as a per-row warp."""
    from scipy.ndimage import gaussian_filter1d as g1d
    cl, fl, name = request.args["cl"], request.args["fl"], request.args["name"]
    x1, y1, x2, y2 = [float(request.args[k]) for k in ("x1", "y1", "x2", "y2")]
    # viewer shows the image 180-rotated; convert to sensor coordinates
    sx1, sy1 = W0-1-x1, H0-1-y1
    sx2, sy2 = W0-1-x2, H0-1-y2
    if abs(sy2 - sy1) < 120:
        return jsonify(error="drag a longer, more vertical stretch of the edge (needs >=120 rows)")
    und = cv2.undistort(cv2.imread(str(RAW[cl] / fl / name), IGN), K, DIST)
    g = cv2.GaussianBlur(cv2.cvtColor(und, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 1.6)
    agx = np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3))
    tr = _trace_edge(agx, sx1, sy1, sx2, sy2)
    if tr is None or len(tr[0]) < 100:
        return jsonify(error="no traceable edge near the drawn line - draw closer to a high-contrast edge")
    rows, xs, wts = tr
    A = np.vstack([rows, np.ones_like(rows)]).T.astype(np.float64)
    coef, *_ = np.linalg.lstsq(A, xs, rcond=None)
    res = xs - A@coef
    med = np.median(res)
    mad = np.median(np.abs(res - med))
    k = np.abs(res - med) < 6*max(mad, 0.4)
    if k.sum() < 100:
        return jsonify(error="edge too noisy to trust (occlusions?) - try another edge")
    coef, *_ = np.linalg.lstsq(A[k], xs[k], rcond=None)
    res = xs - A@coef
    if rows[-1] - rows[0] > 500:      # remove slow drift, keep only the vibration band
        filled = np.interp(np.arange(rows[0], rows[-1]+1), rows[k], res[k])
        res = res - g1d(filled, 500.0/2.355)[rows - rows[0]]
    sig_rows, sig_du = rows[k], res[k]
    dense = np.zeros(H0, np.float32)
    rr0, rr1 = int(sig_rows[0]), int(sig_rows[-1])
    dn = g1d(np.interp(np.arange(rr0, rr1+1), sig_rows, sig_du), 3.0)
    dense[rr0:rr1+1] = dn
    win = np.zeros(H0, np.float32)
    win[rr0:rr1+1] = 1.0
    dense *= g1d(win, 15.0)           # taper to zero outside the evidence
    d2 = np.clip(np.diff(dense), -0.9, 0.9)
    dense = np.concatenate([[dense[0]], dense[0] + np.cumsum(d2)]).astype(np.float32)
    # one edge vouches only for its own neighbourhood: triangular column falloff
    # around the traced edge (like the production zone blend)
    cx_line = float(np.mean(xs[k]))
    wz = np.clip(1.0 - np.abs(np.arange(W0, dtype=np.float32) - cx_line)/1800.0, 0.0, 1.0)
    mxm, mym = np.meshgrid(np.arange(W0, dtype=np.float32), np.arange(H0, dtype=np.float32))
    out = cv2.remap(und, mxm + dense[:, None]*wz[None, :], mym, cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE)
    out = cv2.rotate(out, cv2.ROTATE_180)
    # transient result: return in-memory as a data URI, never written to disk
    ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 90])
    uri = "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()
    return jsonify(img=uri, rows=int(k.sum()),
                   rms=round(float(res[k].std()), 2),
                   p2p=round(float(np.percentile(res[k], 98) - np.percentile(res[k], 2)), 1))


@app.get("/api/cachefile")
def cachefile():
    f = request.args["f"]
    if "/" in f or "\\" in f or ".." in f:
        return "bad path", 400
    return send_file(CACHE / f, mimetype="image/jpeg")


@app.get("/api/inter")
def inter():
    cl, fl, name = request.args["cl"], request.args["fl"], request.args["name"]
    panel = request.args.get("panel", "matches")
    compute_intermediates(cl, fl, name)
    ext = "_signal.png" if panel == "signal" else f"_{panel}.jpg"
    return send_file(CACHE / f"{cl}_{fl}_{name}{ext}")


# ---------------- 4-band debug tab ----------------
BANDS = ["GRE", "RED", "REG", "NIR"]


def _norm_band(fp16):
    m16 = cv2.imread(str(fp16), cv2.IMREAD_UNCHANGED)
    lo, hi = np.percentile(m16, (1, 99.5))
    return (np.clip((m16.astype(np.float32)-lo)/max(hi-lo, 1), 0, 1)*255).astype(np.uint8)


def _sift_homog(imgA, imgB, scale=0.5):
    """Homography A->B via SIFT+RANSAC at half scale. Returns (H, n_inliers)."""
    sift = cv2.SIFT_create(nfeatures=14000, contrastThreshold=0.02)
    a = cv2.resize(imgA, None, fx=scale, fy=scale)
    b = cv2.resize(imgB, None, fx=scale, fy=scale)
    k1, d1 = sift.detectAndCompute(a, None)
    k2, d2 = sift.detectAndCompute(b, None)
    mts = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [g for g, bm in mts if g.distance < 0.82*bm.distance]
    if len(good) < 12:
        return None, 0
    p1 = np.float32([k1[t.queryIdx].pt for t in good])/scale
    p2 = np.float32([k2[t.trainIdx].pt for t in good])/scale
    Hm, mk = cv2.findHomography(p1, p2, cv2.RANSAC, 4.0)
    return Hm, (int(mk.sum()) if mk is not None else 0)


def compute_band_warps(cl, fl, name):
    """Warp all 4 bands into the RGB frame geometry and cache them.

    RED is registered to the RGB red channel (cross-modal, as in production);
    GRE/REG/NIR are registered to RED natively (same modality - robust) and
    composed through RED's homography. Also caches the undistorted RGB red
    channel so /api/rowprof does not have to undistort per request.
    """
    done = CACHE / f"{cl}_{fl}_{name}.bands_done"
    if done.exists():
        return json.loads(done.read_text())
    fp = RAW[cl] / fl / name
    und = cv2.undistort(cv2.imread(str(fp), IGN), K, DIST)
    cv2.imwrite(str(CACHE / f"{cl}_{fl}_{name}_bw_RGB.jpg"), und,
                [cv2.IMWRITE_JPEG_QUALITY, 95])
    mapx, mapy = band_maps()
    w0 = {b: cv2.remap(_norm_band(fp.with_name(name.replace("_RGB.JPG", f"_{b}.TIF"))),
                       mapx, mapy, cv2.INTER_CUBIC) for b in BANDS}
    H_red, n_red = _sift_homog(w0["RED"], und[:, :, 2])
    # guard against corrugation-aliased degenerate H (starburst warp) and
    # rescue with LoFTR where available - same policy as production PLUMB
    from plumb.pipeline import h_sane, loftr_rescue
    if not h_sane(H_red):
        os.environ["LOFTR_RESCUE"] = "1"
        r = loftr_rescue(cv2.cvtColor(und, cv2.COLOR_BGR2GRAY), w0["RED"])
        if r is not None:
            H_red, n_red = r
        # rescue unavailable/failed: keep the SIFT H (previous behaviour)
    info = {}
    for b in BANDS:
        if b == "RED":
            Hb, n = H_red, n_red
        else:
            Hbb, n = _sift_homog(w0[b], w0["RED"])       # same-modality: robust
            Hb = (H_red @ Hbb) if Hbb is not None else H_red
        bw = cv2.warpPerspective(w0[b], Hb, (W0, H0))
        cv2.imwrite(str(CACHE / f"{cl}_{fl}_{name}_bw_{b}.jpg"), bw,
                    [cv2.IMWRITE_JPEG_QUALITY, 95])
        info[b] = n
    done.write_text(json.dumps(info))
    return info


@app.get("/api/band_img")
def band_img():
    cl, fl, name = request.args["cl"], request.args["fl"], request.args["name"]
    band = request.args.get("band", "RGB")
    mode = request.args.get("mode", "img")
    cp = CACHE / f"{cl}_{fl}_{name}_bimg_{band}_{mode}.jpg"
    if not cp.exists():
        compute_band_warps(cl, fl, name)
        src = cv2.imread(str(CACHE / f"{cl}_{fl}_{name}_bw_{band}.jpg"),
                         cv2.IMREAD_UNCHANGED)
        if mode == "sobel":
            g = src[:, :, 2].astype(np.float32) if src.ndim == 3 else src.astype(np.float32)
            m = np.abs(cv2.Sobel(cv2.GaussianBlur(g, (0, 0), 1.6), cv2.CV_32F, 1, 0, ksize=3))
            src = np.clip(m/max(np.percentile(m, 99), 1e-6)*255, 0, 255).astype(np.uint8)
        im = cv2.rotate(src, cv2.ROTATE_180)
        cv2.imwrite(str(cp), im, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return send_file(cp, mimetype="image/jpeg")


_RP_GRAY = {}                                      # (cl,fl,name) -> ({band: gray uint8}, info)


def _rp_gray(cl, fl, name):
    """Decoded gradient channel per band, cached in memory so hover-driven row
    profiles don't re-read 5 JPEGs from disk on every mouse move. Bounded to the
    2 most-recent captures (the app never shows more)."""
    key = (cl, fl, name)
    hit = _RP_GRAY.get(key)
    if hit is None:
        info = compute_band_warps(cl, fl, name)
        g = {}
        for b in ["RGB"] + BANDS:
            src = cv2.imread(str(CACHE / f"{cl}_{fl}_{name}_bw_{b}.jpg"), cv2.IMREAD_UNCHANGED)
            g[b] = src[:, :, 2] if src.ndim == 3 else src
        if len(_RP_GRAY) >= 2:
            _RP_GRAY.pop(next(iter(_RP_GRAY)))
        _RP_GRAY[key] = hit = (g, info)
    return hit


@app.get("/api/rowprof")
def rowprof():
    """|Sobel_x| gradient profile of one display row, for RGB + all 4 bands.
    y is in display coords (viewer shows imagery 180-rotated)."""
    cl, fl, name = request.args["cl"], request.args["fl"], request.args["name"]
    y = max(0, min(H0 - 1, int(float(request.args["y"]))))
    blur = max(0.3, float(request.args.get("blur", 1.6)))
    op = request.args.get("op", "sobel")
    gray, info = _rp_gray(cl, fl, name)
    r = H0 - 1 - y
    r0, r1 = max(0, r-7), min(H0, r+8)
    out = {"y": y, "inliers": info, "series": {}}
    for b in ["RGB"] + BANDS:
        strip = gray[b][r0:r1].astype(np.float32)
        sb = cv2.GaussianBlur(strip, (0, 0), blur)
        g = np.abs(cv2.Scharr(sb, cv2.CV_32F, 1, 0) if op == "scharr"
                   else cv2.Sobel(sb, cv2.CV_32F, 1, 0, ksize=3))
        prof = g[r-r0][::-1]                       # flip x into display orientation
        out["series"][b] = np.round(prof, 1).tolist()
    return jsonify(out)


@app.get("/api/band_patch")
def band_patch():
    """Sobel/Scharr of ONE crop rectangle of a band, tuned blur+operator, for
    the Bands tab's live patch preview. x0..y1 are SENSOR-frame pixel coords;
    the result is rotated 180 into display orientation and locally normalised."""
    cl, fl, name = request.args["cl"], request.args["fl"], request.args["name"]
    band = request.args.get("band", "RGB")
    blur = max(0.3, float(request.args.get("blur", 1.6)))
    op = request.args.get("op", "sobel")
    ow = int(float(request.args.get("ow", 720)))
    x0 = max(0, min(int(float(request.args["x0"])), W0-2))
    x1 = max(x0+1, min(int(float(request.args["x1"])), W0))
    y0 = max(0, min(int(float(request.args["y0"])), H0-2))
    y1 = max(y0+1, min(int(float(request.args["y1"])), H0))
    compute_band_warps(cl, fl, name)
    src = cv2.imread(str(CACHE / f"{cl}_{fl}_{name}_bw_{band}.jpg"), cv2.IMREAD_UNCHANGED)
    g = (src[y0:y1, x0:x1, 2] if src.ndim == 3 else src[y0:y1, x0:x1]).astype(np.float32)
    sb = cv2.GaussianBlur(g, (0, 0), blur)
    m = np.abs(cv2.Scharr(sb, cv2.CV_32F, 1, 0) if op == "scharr"
               else cv2.Sobel(sb, cv2.CV_32F, 1, 0, ksize=3))
    m = np.clip(m/max(np.percentile(m, 99), 1e-6)*255, 0, 255).astype(np.uint8)
    m = cv2.rotate(m, cv2.ROTATE_180)
    h = max(1, int(round(ow*m.shape[0]/max(m.shape[1], 1))))
    m = cv2.resize(m, (ow, h), interpolation=cv2.INTER_LINEAR)
    ok, buf = cv2.imencode(".jpg", m, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return send_file(io.BytesIO(buf.tobytes()), mimetype="image/jpeg")


# ======================= interactive parameter tuning =======================
from scipy.ndimage import gaussian_filter1d as _g1d, median_filter as _medf

CHAN = {"GRE": 1, "RED": 2, "REG": 2, "NIR": 2}
_MEAS_CACHE = {}
_MEAS_ORDER = []


def _tgrad(chan, blur, op):
    a = cv2.GaussianBlur(chan.astype(np.float32), (0, 0), blur)
    if op == "scharr":
        return cv2.Scharr(a, cv2.CV_32F, 1, 0)
    return cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3)


def _tpeaks(row, min_mag, uniq_win, uniq_ratio):
    g = np.abs(row)
    idx = np.flatnonzero((g[1:-1] >= g[:-2]) & (g[1:-1] > g[2:]) &
                         (g[1:-1] > min_mag)) + 1
    keep = []
    for i in idx:
        lo, hi = max(0, i-uniq_win), min(len(g), i+uniq_win+1)
        w = g[lo:hi].copy(); w[max(0, i-lo-4):i-lo+5] = 0
        if w.max() < uniq_ratio*g[i]:
            keep.append(i)
    return keep


def _tedge_samples(rgb_chan, ref, valid, P, veg):
    a = _tgrad(rgb_chan, P["blur"], P["op"]); b = _tgrad(ref, P["blur"], P["op"])
    min_mag = np.percentile(np.abs(b[valid]), P["min_mag_pct"])
    H, W = a.shape; s = P["search"]; out = {}
    for y in range(8, H-8, P["step_y"]):
        if not valid[y].any():
            continue
        rb = b[y]; ra = a[y]; arb = np.abs(rb); samples = []
        for xr in _tpeaks(rb, min_mag, P["uniq_win"], P["uniq_ratio"]):
            if xr < s+2 or xr >= W-s-2 or not valid[y, xr-s:xr+s+1].all():
                continue
            if veg is not None and veg[y, xr] > P["veg_max"]:
                continue
            sign = np.sign(rb[xr])
            if P["subref"]:
                dr = arb[xr-1]-2*arb[xr]+arb[xr+1]
                sref = float(np.clip((arb[xr-1]-arb[xr+1])/(2*dr), -1, 1)) if abs(dr) > 1e-9 else 0.0
            else:
                sref = 0.0
            xrs = xr+sref; lo, hi = xr-s, xr+s+1
            seg = ra[lo:hi]*sign; j = int(np.argmax(seg))
            if seg[j] < P["match_ratio"]*abs(rb[xr]) or j in (0, len(seg)-1):
                continue
            seg2 = seg.copy(); seg2[max(0, j-4):j+5] = 0
            if seg2.max() > P["runner_ratio"]*seg[j]:
                continue
            den = seg[j-1]-2*seg[j]+seg[j+1]
            sub = np.clip((seg[j-1]-seg[j+1])/(2*den), -1, 1) if abs(den) > 1e-9 else 0.0
            samples.append(((lo+j+sub)-xrs, min(abs(rb[xr])/(min_mag*3), 1.0), float(xrs)))
        if samples:
            out[float(y)] = np.array(samples)
    return out


def _tchain(samples, P):
    """Parameterised chain linking + per-chain Gaussian detrend.
    Returns (residual dict {y:[(du,w,x)]}, kept, dropped)."""
    link, gap, min_len = P["link_px"], P["gap_rows"], P["min_len"]
    rows = sorted(samples); chains = []; active = []
    for y in rows:
        blk = samples[y]; used = set(); na = []
        for (ly, lx, ci) in active:
            if y-ly > gap:
                continue
            best, bd = None, link
            for si in range(len(blk)):
                if si in used:
                    continue
                d = abs(blk[si, 2]-lx)
                if d < bd:
                    best, bd = si, d
            if best is None:
                na.append((ly, lx, ci)); continue
            used.add(best); c = chains[ci]
            c["ys"].append(y); c["du"].append(blk[best, 0]); c["x"].append(blk[best, 2]); c["w"].append(blk[best, 1])
            na.append((y, blk[best, 2], ci))
        for si in range(len(blk)):
            if si not in used:
                chains.append(dict(ys=[y], du=[blk[si, 0]], x=[blk[si, 2]], w=[blk[si, 1]]))
                na.append((y, blk[si, 2], len(chains)-1))
        active = na
    sigma = max(P["trend_cut"]/2.355/max(P["step_y"], 1), 2.0)
    out = {}; kept = 0; dropped = 0
    for c in chains:
        ys = np.array(c["ys"])
        if ys[-1]-ys[0] < min_len:
            dropped += 1; continue
        kept += 1
        du = np.array(c["du"], float)
        trend = _g1d(du, sigma, mode="nearest") if P.get("detrend", 1) else np.mean(du)
        resid = du - trend                       # detrend=0 ablates the high-pass (DC only)
        for y, du, w, x in zip(ys, resid, c["w"], c["x"]):
            out.setdefault(float(y), []).append((du, w, x))
    return {y: np.array(v) for y, v in out.items()}, kept, dropped


def _tagx(g8):
    return np.abs(cv2.Sobel(cv2.GaussianBlur(g8.astype(np.float32), (0, 0), 1.6),
                            cv2.CV_32F, 1, 0, ksize=3))


def _ttile_shifts(A, B, x0, x1, SH=30):
    a = A[:, x0:x1].astype(np.float32); a = a-a.mean(axis=1, keepdims=True)
    na = np.linalg.norm(a, axis=1)+1e-6
    C = np.empty((H0, 2*SH+1), np.float32)
    for k, s in enumerate(range(-SH, SH+1)):
        bb = B[:, x0+s:x1+s].astype(np.float32); bb = bb-bb.mean(axis=1, keepdims=True)
        C[:, k] = (a*bb).sum(axis=1)/(na*(np.linalg.norm(bb, axis=1)+1e-6))
    j = np.argmax(C, axis=1); pk = C[np.arange(H0), j]
    ok = (pk > 0.45) & (j > 0) & (j < 2*SH)
    du = -(j.astype(np.float32)-SH); du[~ok] = np.nan
    return du


def _tune_params():
    a = request.args
    def f(k, d): return float(a.get(k, d))
    def i(k, d): return int(float(a.get(k, d)))
    return dict(
        op=a.get("op", "sobel"), blur=f("blur", 1.6), search=i("search", 14),
        min_mag_pct=f("min_mag_pct", 94), uniq_win=i("uniq_win", 18),
        uniq_ratio=f("uniq_ratio", 0.7), match_ratio=f("match_ratio", 0.5),
        runner_ratio=f("runner_ratio", 0.75), veg_max=f("veg_max", 0.45),
        step_y=max(1, i("step_y", 2)), subref=i("subref", 0),
        link_px=f("link_px", 4), gap_rows=i("gap_rows", 12), min_len=i("min_len", 40),
        trend_cut=f("trend_cut", 500), min_samples=i("min_samples", 3),
        detrend=i("detrend", 1))


@app.get("/api/tune")
def tune():
    cl, fl, name = request.args["cl"], request.args["fl"], request.args["name"]
    P = _tune_params()
    score = int(float(request.args.get("score", 0)))
    compute_band_warps(cl, fl, name)

    def bwc(b):
        im = cv2.imread(str(CACHE / f"{cl}_{fl}_{name}_bw_{b}.jpg"), cv2.IMREAD_UNCHANGED)
        return im[:, :, 2] if im.ndim == 3 else im
    und = cv2.imread(str(CACHE / f"{cl}_{fl}_{name}_bw_RGB.jpg"), cv2.IMREAD_COLOR)
    raw_bw = {b: bwc(b) for b in BANDS}
    valid = {b: (raw_bw[b] > 2) for b in BANDS}
    f32 = und.astype(np.int16)
    exg = 2*f32[:, :, 1]-f32[:, :, 2]-f32[:, :, 0]
    veg = cv2.blur((exg > max(20, np.percentile(exg, 60))).astype(np.float32), (31, 31))

    mkeys = ("op", "blur", "search", "min_mag_pct", "uniq_win", "uniq_ratio",
             "match_ratio", "runner_ratio", "veg_max", "step_y", "subref")
    mhash = (cl, fl, name) + tuple(P[k] for k in mkeys)
    if mhash in _MEAS_CACHE:
        per_band = _MEAS_CACHE[mhash]
    else:
        per_band = {b: _tedge_samples(und[:, :, CHAN[b]], raw_bw[b], valid[b], P, veg)
                    for b in BANDS}
        _MEAS_CACHE[mhash] = per_band; _MEAS_ORDER.append(mhash)
        while len(_MEAS_ORDER) > 6:
            _MEAS_CACHE.pop(_MEAS_ORDER.pop(0), None)

    row_all = {}; kept = 0; dropped = 0; nsamp = 0; alldu = []
    for b in BANDS:
        res, k, d = _tchain(per_band[b], P)
        kept += k; dropped += d
        for y, blk in res.items():
            row_all.setdefault(int(y), []).extend(blk[:, 0].tolist())
            alldu.extend(blk[:, 0].tolist())
    nsamp = len(alldu)
    sig_r = np.full(H0, np.nan)
    for y, v in row_all.items():
        if len(v) >= P["min_samples"]:
            sig_r[y] = np.median(v)
    rv = np.flatnonzero(np.isfinite(sig_r))
    if len(rv) >= 2:
        D = np.interp(np.arange(H0), rv, sig_r[rv]).astype(np.float32)
        D = _medf(D, 9)
        hv = np.zeros(H0, np.float32); hv[rv] = 1
        Wv = np.clip(_g1d((_g1d(hv, 10) > 0.05).astype(np.float32), 15.0), 0, 1)
        sig = (D*Wv).astype(np.float32)
    else:
        sig = np.zeros(H0, np.float32)

    ds = 4                                       # downsample signal for transport
    out = dict(nsamp=nsamp, cov=int(len(rv)), kept=kept, dropped=dropped,
               sig=np.round(sig[::ds], 3).tolist(), ds=ds,
               meas_duabs=round(float(np.mean(np.abs(alldu))) if alldu else 0, 3),
               sig_rms=round(float(sig.std()), 3),
               sig_p2p=round(float(np.percentile(sig, 98)-np.percentile(sig, 2)), 3) if len(rv) else 0.0,
               params=P)

    do_crop = score or int(float(request.args.get("crop", 0)))
    if do_crop and len(rv) >= 2:
        mxm, mym = np.meshgrid(np.arange(W0, dtype=np.float32), np.arange(H0, dtype=np.float32))
        corr = cv2.remap(und, (mxm+sig[:, None]).astype(np.float32), mym,
                         cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        if score:                                # metrics are the slow part -> opt-in
            ext = em.chain_detrend(em.edge_samples(corr[:, :, 2], raw_bw["RED"], valid["RED"],
                                   search=14, step_y=P["step_y"], veg=veg, min_mag_pct=94.0),
                                   min_len_rows=40, step_y=P["step_y"])
            if ext:
                med = np.array([float(np.median(ext[y][:, 0])) for y in sorted(ext)])
                du = np.concatenate([bl[:, 0] for bl in ext.values()])
                out["cm_mean"] = round(float(np.abs(du).mean()), 3)
                out["cm_rms"] = round(float(med.std()), 3)
            gNIR = _tagx(raw_bw["NIR"]); gC = _tagx(corr[:, :, 2]); vals = []
            for x0 in range(150, W0-450, 300):
                if veg[:, x0:x0+300].mean() > 0.4:
                    continue
                du = _ttile_shifts(gC, gNIR, x0, x0+300)
                ok = np.isfinite(du); r = np.flatnonzero(ok)
                if len(r) < 200:
                    continue
                d = np.interp(np.arange(r[0], r[-1]+1), r, du[ok]); d = _medf(d, 13)
                vals.append(float((d-_g1d(d, 250/2.355)).std()))
            out["probe"] = round(float(np.mean(vals)), 3) if vals else None
        # full before/after frames (display orientation), returned separately so the UI can
        # show them side-by-side with synced pan/zoom and let the user drag to any AOI
        DW = 1600                                # display width (downsized from W0=4608)
        def _b64full(im):
            d = cv2.rotate(im, cv2.ROTATE_180)
            d = cv2.resize(d, (DW, int(round(im.shape[0]*DW/im.shape[1]))), interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", d, [cv2.IMWRITE_JPEG_QUALITY, 85])
            return "data:image/jpeg;base64," + base64.b64encode(buf).decode()
        out["cmp_raw"] = _b64full(und)           # RAW (undistorted), full frame
        out["cmp_corr"] = _b64full(corr)         # jello-corrected, full frame
    return jsonify(out)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5062, threaded=True)
