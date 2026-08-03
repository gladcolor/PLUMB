"""4-band chain-median jello correction, full coverage.
argv: flight capture prefix"""
import sys, os
sys.path.insert(0, r"d:\OneDrive_Emory\OneDrive - Emory\Research_doc\larvae\jello_restore\rs_correct")
sys.stdout.reconfigure(errors="replace")
import numpy as np, cv2
if os.environ.get("CV_THREADS"):
    cv2.setNumThreads(int(os.environ["CV_THREADS"]))
from scipy.ndimage import gaussian_filter1d as g1d
from dataset_index import index_captures
import measure_wobble as mw
import edge_measure as em

FLIGHT, NUM, PRE = sys.argv[1], int(sys.argv[2]), sys.argv[3]
OUT_JPG = sys.argv[4] if len(sys.argv) > 4 else None
S = r"C:\tmp\claude\d--OneDrive-Emory-OneDrive---Emory-Research-doc-larvae\0479dfe9-e809-4015-83ec-f5779c142287\scratchpad"
F, PP = mw.F_PX, mw.PP_PX
K = np.array([[F,0,PP[0]],[0,F,PP[1]],[0,0,1]])
DIST = np.array([0.187579625,-0.498057261,-0.000493436,-0.000061412,0.41191994])
H0, W0 = 3456, 4608
fr_, cxr, cyr, a3, a5 = 952.2, 657.97, 470.90, 0.008435, -0.144486


def h_sane(H):
    """Reject degenerate homographies (corrugation-aliased SIFT can lock a
    wrong-but-consistent H: F7-0046 shipped uncorrected because of one).
    Healthy residual H moves interior points ~200px median; degenerate ~1400px.
    Interior grid only - the analytic model legitimately diverges at corners."""
    if H is None:
        return False
    gx, gy = np.meshgrid(np.linspace(0.2, 0.8, 5)*W0, np.linspace(0.2, 0.8, 5)*H0)
    grid = np.float32(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(-1, 1, 2)
    d = cv2.perspectiveTransform(grid, H) - grid
    return float(np.median(np.linalg.norm(d.reshape(-1, 2), axis=1))) < 600.0


def h_sane_nb(H):
    """Neighbor-frame variant: inter-frame H legitimately shifts ~1000+px
    (footprint displacement), so gate on displacement SPREAD instead -
    healthy neighbor H spread ~200-350px, degenerate starburst >>800px."""
    if H is None:
        return False
    gx, gy = np.meshgrid(np.linspace(0.2, 0.8, 5)*W0, np.linspace(0.2, 0.8, 5)*H0)
    grid = np.float32(np.stack([gx.ravel(), gy.ravel()], 1)).reshape(-1, 1, 2)
    d = cv2.perspectiveTransform(grid, H) - grid
    mag = np.linalg.norm(d.reshape(-1, 2), axis=1)
    return float(np.percentile(mag, 90) - np.percentile(mag, 10)) < 800.0


def loftr_rescue(gray_full, ref0_full):
    """LoFTR registration fallback for a degenerate SIFT homography (validated
    on F7-0046: 1694 inliers where SIFT locked degenerate). Returns (H, inl)
    or None. Lazy import; any failure falls back to band-skip."""
    if os.environ.get("LOFTR_RESCUE") != "1":
        return None
    try:
        import torch
        from kornia.feature import LoFTR
        cl = cv2.createCLAHE(2.0, (16, 16))
        aa = cl.apply(cv2.resize(gray_full, (768, 576))).astype(np.float32)/255
        bb = cl.apply(cv2.resize(ref0_full, (768, 576))).astype(np.float32)/255
        m = LoFTR(pretrained="outdoor").to("cuda").eval()
        with torch.inference_mode():
            o = m({"image0": torch.from_numpy(aa)[None, None].cuda(),
                   "image1": torch.from_numpy(bb)[None, None].cuda()})
        k0 = o["keypoints0"].cpu().numpy()
        k1 = o["keypoints1"].cpu().numpy()
        cf = o["confidence"].cpu().numpy()
        del m, o
        torch.cuda.empty_cache()
        sel = cf > 0.3
        if sel.sum() < 12:
            return None
        sx, sy = W0/768.0, H0/576.0
        Hn, mk = cv2.findHomography(k1[sel]*[sx, sy], k0[sel]*[sx, sy],
                                    cv2.RANSAC, 8.0)
        if Hn is not None and mk.sum() >= 10 and h_sane(Hn):
            return Hn, int(mk.sum())
    except Exception as e:
        print("LoFTR rescue failed:", e)
    return None

caps = index_captures(FLIGHT)
files = caps[NUM]
rgb = cv2.imread(files["RGB"], cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
und = cv2.undistort(rgb, K, DIST)
us, vs = np.meshgrid(np.arange(W0, dtype=np.float64), np.arange(H0, dtype=np.float64))
x = (us-PP[0])/F; y = (vs-PP[1])/F
rad = np.sqrt(x*x+y*y); theta = np.arctan(rad)
rf = fr_*(theta + a3*theta**3 + a5*theta**5)
fac = np.where(rad > 1e-9, rf/(rad*F), fr_/F)
mapx = (cxr - x*F*fac).astype(np.float32)
mapy = (cyr - y*F*fac).astype(np.float32)
sift = cv2.SIFT_create(nfeatures=14000, contrastThreshold=0.02)
f32 = und.astype(np.int16)
exg = 2*f32[:,:,1]-f32[:,:,2]-f32[:,:,0]
veg = cv2.blur((exg > max(20, np.percentile(exg, 60))).astype(np.float32), (31, 31))

smp = {}
ref_red = None
mono_red = None
H_red = None
for band, chan in (("RED", 2), ("GRE", 1), ("REG", 2), ("NIR", 2)):
    if band not in files:
        continue
    m16 = cv2.imread(files[band], cv2.IMREAD_UNCHANGED)
    if m16 is None:
        continue
    lo, hi = np.percentile(m16, (1, 99.5))
    mono = (np.clip((m16.astype(np.float32)-lo)/max(hi-lo,1), 0, 1)*255).astype(np.uint8)
    ref0 = cv2.remap(mono, mapx, mapy, cv2.INTER_CUBIC)
    val0 = (cv2.remap(np.full_like(mono, 255), mapx, mapy, cv2.INTER_NEAREST) > 128)
    k1, d1 = sift.detectAndCompute(cv2.resize(ref0, None, fx=0.5, fy=0.5), None)
    k2, d2 = sift.detectAndCompute(cv2.resize(und[:,:,chan], None, fx=0.5, fy=0.5), None)
    mts = cv2.BFMatcher(cv2.NORM_L2).knnMatch(d1, d2, k=2)
    good = [g for g, b in mts if g.distance < 0.82*b.distance]
    Hb = None
    inl_b = 0
    if len(good) >= 40:
        p1 = np.float32([k1[t.queryIdx].pt for t in good])*2
        p2 = np.float32([k2[t.trainIdx].pt for t in good])*2
        Hb, mkb = cv2.findHomography(p1, p2, cv2.RANSAC, 4.0)
        if Hb is not None and mkb.sum() < 25:
            Hb = None
        if Hb is not None:
            inl_b = int(mkb.sum())
    if Hb is not None and not h_sane(Hb):
        print(f"{band}: DEGENERATE homography rejected ({inl_b} inl)")
        Hb = None
    if Hb is None and band == "RED":
        res = loftr_rescue(cv2.cvtColor(und, cv2.COLOR_BGR2GRAY), ref0)
        if res is not None:
            Hb, inl_b = res
            print(f"RED: LoFTR rescue registration ({inl_b} inl)")
    if Hb is None and mono_red is not None and H_red is not None:
        # ANCHOR CHAINING (from overlay report): band -> RED mono-to-mono,
        # then inherit RED calibrated chain to RGB
        ka, da = sift.detectAndCompute(mono, None)
        kb2, db2 = sift.detectAndCompute(mono_red, None)
        mts2 = cv2.BFMatcher(cv2.NORM_L2).knnMatch(da, db2, k=2)
        good2 = [g for g, b in mts2 if g.distance < 0.82*b.distance]
        if len(good2) >= 30:
            q1 = np.float32([ka[t.queryIdx].pt for t in good2])
            q2 = np.float32([kb2[t.trainIdx].pt for t in good2])
            Hm, mkm = cv2.findHomography(q1, q2, cv2.RANSAC, 3.0)
            if Hm is not None and mkm.sum() >= 20:
                mono_c = cv2.warpPerspective(mono, Hm, (1280, 960))
                ref0 = cv2.remap(mono_c, mapx, mapy, cv2.INTER_CUBIC)
                vmask = cv2.warpPerspective(np.full_like(mono, 255), Hm, (1280, 960))
                val0 = (cv2.remap(vmask, mapx, mapy, cv2.INTER_NEAREST) > 128)
                Hb = H_red
                print(f"{band}: anchor-chained via RED (m2m inl={int(mkm.sum())})")
    if Hb is None:
        print(band, "skip: no registration"); continue
    refb = cv2.warpPerspective(ref0, Hb, (W0, H0))
    vb = cv2.warpPerspective(val0.astype(np.uint8)*255, Hb, (W0, H0)) > 128
    if band == "RED":
        ref_red, valid_red = refb, vb
        mono_red = mono
        H_red = Hb
    ext = em.chain_detrend(em.edge_samples(und[:,:,chan], refb, vb, search=14,
                                           step_y=1, veg=veg, min_mag_pct=94.0),
                           min_len_rows=40, step_y=1)
    ns = sum(len(v) for v in ext.values())
    print(f"{band}: inl={inl_b} chains={ns}")
    for yy, blk in ext.items():
        smp[yy] = np.vstack([smp[yy], blk]) if yy in smp else blk
n_s = sum(len(v) for v in smp.values())
print(f"pooled 4-band chain samples={n_s} rows={len(smp)}")

# NEIGHBOR-FRAME CORNER PATCH: the fisheye low-res ring (res_ratio<0.19)
# cannot be measured from any band; neighbor RGB centers see it sharply.
th_grid = np.linspace(0, 0.75, 400)
rr = (fr_*(1 + 3*a3*th_grid**2 + 5*a5*th_grid**4)) * (np.cos(th_grid)**2) / F
th0 = th_grid[np.argmax(rr < 0.19)] if (rr < 0.19).any() else None
if th0 and th0 > 0:
    r0_px = np.tan(th0) * F
    import neighbor_measure as nm
    for nb in (NUM+1, NUM-1):
        fn = caps.get(nb)
        if not fn or "RGB" not in fn:
            continue
        rgb_n = cv2.imread(fn["RGB"], cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR)
        und_n = cv2.undistort(rgb_n, K, DIST)
        g_i = cv2.cvtColor(und, cv2.COLOR_BGR2GRAY)
        g_n = cv2.cvtColor(und_n, cv2.COLOR_BGR2GRAY)
        kA, dA = sift.detectAndCompute(cv2.resize(g_n, None, fx=0.5, fy=0.5), None)
        kB, dB = sift.detectAndCompute(cv2.resize(g_i, None, fx=0.5, fy=0.5), None)
        mtsN = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dA, dB, k=2)
        goodN = [g for g, b in mtsN if g.distance < 0.8*b.distance]
        if len(goodN) < 30:
            print(f"neighbor {nb}: few matches {len(goodN)}"); continue
        q1 = np.float32([kA[t.queryIdx].pt for t in goodN])*2
        q2 = np.float32([kB[t.trainIdx].pt for t in goodN])*2
        Hn, mkN = cv2.findHomography(q1, q2, cv2.RANSAC, 5.0)
        if Hn is None or mkN.sum() < 20 or not h_sane_nb(Hn):
            print(f"neighbor {nb}: homography weak/degenerate ({len(goodN)} matches, "
                  f"{0 if Hn is None else int(mkN.sum())} inl)"); continue
        inl_n = int(mkN.sum())
        ref_n = cv2.warpPerspective(cv2.cvtColor(und_n, cv2.COLOR_BGR2GRAY), Hn, (W0, H0))
        val_n = cv2.warpPerspective(np.full((H0, W0), 255, np.uint8), Hn, (W0, H0)) > 128
        ext = em.chain_detrend(em.edge_samples(und[:,:,2]*0 + cv2.cvtColor(und, cv2.COLOR_BGR2GRAY),
                                               ref_n, val_n, search=14, step_y=1,
                                               veg=veg, min_mag_pct=94.0),
                               min_len_rows=40, step_y=1)
        added = 0
        for yy, blk in ext.items():
            ring = ((blk[:, 3]-PP[0])**2 + (yy-PP[1])**2) > r0_px*r0_px
            if not ring.any():
                continue
            sub = blk[ring].copy()
            sub[:, 2] = np.minimum(sub[:, 2], 0.4)   # reduced weight
            smp[yy] = np.vstack([smp[yy], sub]) if yy in smp else sub
            added += int(ring.sum())
        print(f"neighbor {nb}: inl={inl_n} ring-chains added={added} (r0={r0_px:.0f}px)")
        if added > 500:
            break

ZC = np.array([576.0, 1728.0, 2880.0, 4032.0])   # zone centres
row_du = np.full(H0, np.nan)
row_z = np.full((4, H0), np.nan)
for yy, blk in smp.items():
    du = blk[:, 0]; xs = blk[:, 3]
    med = np.median(du)
    keep = np.abs(du - med) < 6.0
    if keep.sum() < 1:
        continue
    row_du[int(yy)] = np.median(du[keep])
    for zi in range(4):
        mz = keep & (np.abs(xs - ZC[zi]) < 864.0)
        if mz.sum() >= 1:
            row_z[zi, int(yy)] = np.median(du[mz])

# BLOCK FALLBACK for chain-free rows (coarse but real evidence)
if ref_red is not None:
    mb = mw.measure(und, cv2.resize(ref_red, (1280, 960), interpolation=cv2.INTER_AREA),
                    None, band_channel=2, block_h=24, block_w=256, step_y=8,
                    step_x=64, min_score=0.30, H_full=np.diag([3.6, 3.6, 1.0]))
    n_fill = 0
    filled = []
    for i, yb in enumerate(mb["y"]):
        yi = int(yb)
        lo_, hi_ = max(0, yi-16), min(H0, yi+17)
        if np.isnan(row_du[lo_:hi_]).all() and mb["mad"][i] < 5.0:
            row_du[yi] = mb["dx"][i]
            filled.append(yi)
            n_fill += 1
    # Safety (F6-0077 case): a block-only row is a single coarse measurement in
    # an otherwise evidence-free span; one bad value (+20 px) seeded a
    # fabricated full-width oscillation via interpolation. Require a bounded
    # magnitude AND corroboration by any evidence row within +-24 rows.
    n_drop = 0
    for yi in filled:
        v = float(row_du[yi])
        near = [float(row_du[r]) for r in range(max(0, yi-24), min(H0, yi+25))
                if r != yi and np.isfinite(row_du[r])]
        if abs(v) > 12.0 or not any(abs(v - w) <= 4.0 for w in near):
            row_du[yi] = np.nan
            n_drop += 1
    print(f"block-fallback rows filled: {n_fill - n_drop} (dropped {n_drop}: |dx|>12 or uncorroborated)")

def dense_sig(rd, fallback):
    rd2 = np.where(np.isfinite(rd), rd, fallback)
    hv = np.flatnonzero(np.isfinite(rd2))
    if len(hv) < 10:   # no usable evidence: zero correction, not a crash
        return np.zeros(H0)
    dn = np.interp(np.arange(H0), hv, rd2[hv])
    dn = g1d(dn, 3.0)
    ix = np.clip(np.searchsorted(hv, np.arange(H0)), 1, len(hv)-1)
    ds = np.minimum(np.abs(np.arange(H0)-hv[ix-1]), np.abs(hv[ix]-np.arange(H0)))
    ww = g1d(np.clip(1.2 - ds/40.0, 0, 1), 10.0)
    s_ = dn * ww
    s2 = np.clip(np.diff(s_), -0.9, 0.9)
    return np.concatenate([[s_[0]], s_[0]+np.cumsum(s2)])
have = np.flatnonzero(np.isfinite(row_du))
sigs = [dense_sig(row_z[zi], row_du) for zi in range(4)]
zcov = [int(np.isfinite(row_z[zi]).sum()) for zi in range(4)]
span = f"{have.min()}-{have.max()}" if len(have) else "NONE (zero correction)"
print(f"coverage rows={len(have)} span {span} zone rows={zcov} amps={[round(float(np.std(s)),2) for s in sigs]}")
mxm, mym = np.meshgrid(np.arange(W0, dtype=np.float32), np.arange(H0, dtype=np.float32))
xw = np.arange(W0, dtype=np.float32)
corrsig = np.zeros((H0, W0), np.float32)
wsum = np.zeros(W0, np.float32)
for zi in range(4):
    wz = np.clip(1.0 - np.abs(xw - ZC[zi]) / 1152.0, 0, 1)
    corrsig += sigs[zi].astype(np.float32)[:, None] * wz[None, :]
    wsum += wz
corrsig /= np.maximum(wsum, 1e-6)[None, :]
map_x = mxm + corrsig
corr = cv2.remap(und, map_x, mym, cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
if OUT_JPG:
    import jpeg_meta
    jpeg_meta.imwrite_with_meta(OUT_JPG, corr, files["RGB"], quality=95)
    # delivered geometry is lens-undistorted: zero the XMP distortion tag
    # (same-length in-place replacement; XML allows trailing spaces)
    import re as _re
    _b = open(OUT_JPG, "rb").read()
    _m = _re.search(rb'(Camera:PerspectiveDistortion=")([^"]+)(")', _b)
    if _m and len(_m.group(2)) >= 9:
        _new = b"0,0,0,0,0" + b" "*(len(_m.group(2))-9)
        open(OUT_JPG, "wb").write(_b[:_m.start(2)] + _new + _b[_m.end(2):])
    print("OUT", OUT_JPG)
    sys.exit(0)
cv2.imwrite(S + f"\\{PRE}_full_restored.jpg", corr, [cv2.IMWRITE_JPEG_QUALITY, 95])
# content crop: the maroon-stripe roof corner (raw bottom-right), viewer orient
a = cv2.rotate(und[2696:3456, 3560:4608], cv2.ROTATE_180)
b = cv2.rotate(corr[2696:3456, 3560:4608], cv2.ROTATE_180)
sep = np.full((760, 10, 3), 255, np.uint8)
side = np.hstack([a, sep, b])
sc = 1250/side.shape[1]
side = cv2.resize(side, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
cv2.putText(side, "MAROON ROOF (viewer orient) L=orig R=restored", (6, 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)
cv2.imwrite(S + f"\\{PRE}_maroon.jpg", side, [cv2.IMWRITE_JPEG_QUALITY, 92])
print("saved", PRE)

