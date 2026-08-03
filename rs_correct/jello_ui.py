"""Parameter-tuning web UI for the Sequoia RGB jello (rolling-shutter wobble)
correction.

    python jello_ui.py            ->  http://127.0.0.1:5059

Pick a capture, press "Measure" (~20-40 s, cached), then tune the signal
conditioning parameters live and preview before/after with a draggable
divider. "Save full-res" writes the corrected JPEG (EXIF/GPS/XMP preserved)
into ../restored_rgb2. A background batch over all captures is also available.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import sys
import threading
import time

import cv2
import numpy as np
from flask import Flask, jsonify, request

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import dataset_index
import direct_correct as dc
import jpeg_meta
import measure_wobble as mw
import xband

DATA_DIR = (r"D:\OneDrive_Emory\OneDrive - Emory"
            r"\EC-ENV Next Gen LSM Ethiopia - General"
            r"\Drone Data Jigjiga with Beka\clustr16_raw data"
            r"\1781960332355_remote")
OUT_DIR = os.path.abspath(os.path.join(_HERE, "..", "restored_rgb2"))
CACHE_DIR = os.path.abspath(os.path.join(_HERE, "..", "analysis", "cache"))
os.makedirs(CACHE_DIR, exist_ok=True)

app = Flask(__name__)
LOCK = threading.Lock()
STATE = {"rgb": None, "mono8": None, "cap": None, "band": None,
         "m1": None, "m1_key": None, "m2": None, "m2_key": None}
BIAS = mw.load_bias()
BATCH = {"running": False, "stop": False, "done": 0, "total": 0, "log": []}

PAIRS = {}          # num -> (rgb_path, tif_path) for current band
BAND = "RED"


def load_pairs(band):
    global PAIRS, BAND
    BAND = band
    PAIRS = {n: (r, t) for n, r, t in dataset_index.rgb_tif_pairs(DATA_DIR, band)}


load_pairs("RED")


def meas_key(cap, band, p):
    s = json.dumps([cap, band, p["block_h"], p["step_x"], p["step_y"],
                    p["search"], p["min_score"]], sort_keys=True)
    return hashlib.md5(s.encode()).hexdigest()[:12]


def cached_measure(img, mono8, key, search, H_full, p):
    path = os.path.join(CACHE_DIR, f"m_{key}.npz")
    if os.path.exists(path):
        z = np.load(path, allow_pickle=False)
        return {k: z[k] for k in ("y", "dx", "dy", "n_blocks", "mad")} | {
            "H": z["H"], "ninl": int(z["ninl"]), "reg_rms": float(z["reg_rms"])}
    m = mw.measure(img, mono8, BIAS, band_channel=2, block_h=p["block_h"],
                   step_y=p["step_y"], step_x=p["step_x"], search=search,
                   min_score=p["min_score"], H_full=H_full)
    np.savez_compressed(path, y=m["y"], dx=m["dx"], dy=m["dy"],
                        n_blocks=m["n_blocks"], mad=m["mad"], H=m["H"],
                        ninl=m["ninl"], reg_rms=m["reg_rms"])
    return m


def condition(m, H0, p):
    kw = dict(trend_cutoff_rows=p["trend_cutoff"], noise_sigma_rows=p["noise_sigma"],
              gain=p["gain"], block_h=p["block_h"], mad_meas=m["mad"],
              mad_thresh=p["mad_thresh"], max_shift=p["max_shift"])
    dx, _ = dc.condition_signal(m["y"], m["dx"], H0, **kw)
    dy, _ = dc.condition_signal(m["y"], m["dy"], H0, **kw)
    return dx, dy


def compose_maps(shape, dx1, dy1, dx2, dy2):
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
    map_y = np.repeat((yq1).astype(np.float32)[:, None], W0, axis=1)
    map_x = (np.arange(W0, dtype=np.float32)[None, :]
             + (dx1q + dx2q).astype(np.float32)[:, None])
    return map_x, map_y


def render_correction(p):
    """Assumes STATE holds the capture's rgb/mono/m1 (+m2 if passes=2).
    Returns (final_img, dx1, dy1, after_metrics_or_None)."""
    rgb = STATE["rgb"]
    H0 = rgb.shape[0]
    dx1, dy1 = condition(STATE["m1"], H0, p)
    if p["passes"] >= 2 and STATE["m2"] is not None:
        dx2, dy2 = condition(STATE["m2"], H0, p)
        mx, my = compose_maps(rgb.shape, dx1 * p["strength"], dy1 * p["strength"],
                              dx2 * p["strength"], dy2 * p["strength"])
    else:
        mx, my = dc.build_remap_rows(rgb.shape, dx1 * p["strength"], dy1 * p["strength"])
    return dc.correct_image(rgb, mx, my), dx1, dy1


def jpg64(img, width=None, q=88):
    if width and img.shape[1] > width:
        sc = width / img.shape[1]
        img = cv2.resize(img, None, fx=sc, fy=sc, interpolation=cv2.INTER_AREA)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(enc.tobytes()).decode()


def params_from(req):
    d = req.get_json(force=True)
    def f(k, dv): return float(d.get(k, dv))
    def i(k, dv): return int(d.get(k, dv))
    return d, dict(block_h=i("block_h", 24), step_x=i("step_x", 160),
                   step_y=i("step_y", 8), search=i("search", 24),
                   min_score=f("min_score", 0.30),
                   trend_cutoff=f("trend_cutoff", 500), noise_sigma=f("noise_sigma", 5),
                   gain=f("gain", 1.0), max_shift=f("max_shift", 30),
                   mad_thresh=f("mad_thresh", 6), passes=i("passes", 2),
                   strength=f("strength", 1.0), quality=i("quality", 95))


@app.route("/captures")
def captures():
    return jsonify(sorted(PAIRS.keys()))


@app.route("/measure", methods=["POST"])
def measure_ep():
    d, p = params_from(request)
    cap = int(d["capture"])
    with LOCK:
        rgb_path, tif_path = PAIRS[cap]
        key1 = meas_key(cap, BAND, p)
        if STATE["cap"] != cap or STATE["band"] != BAND:
            STATE["rgb"], STATE["mono8"] = xband.load_pair(rgb_path, tif_path)
            STATE["cap"], STATE["band"] = cap, BAND
            STATE["m1"] = STATE["m2"] = None
            STATE["m1_key"] = STATE["m2_key"] = None
        if STATE["m1"] is None or STATE["m1_key"] != key1:
            STATE["m1"] = cached_measure(STATE["rgb"], STATE["mono8"], key1,
                                         p["search"], None, p)
            STATE["m1_key"] = key1
            STATE["m2"] = None
        m1 = STATE["m1"]
        if p["passes"] >= 2:
            # pass-2 measurement depends on pass-1 conditioning -> hash those too
            cond_sig = json.dumps([p["trend_cutoff"], p["noise_sigma"], p["gain"],
                                   p["max_shift"], p["mad_thresh"]])
            key2 = key1 + "_p2_" + hashlib.md5(cond_sig.encode()).hexdigest()[:8]
            if STATE["m2"] is None or STATE["m2_key"] != key2:
                H0 = STATE["rgb"].shape[0]
                dx1, dy1 = condition(m1, H0, p)
                mx1, my1 = dc.build_remap_rows(STATE["rgb"].shape, dx1, dy1)
                corr1 = dc.correct_image(STATE["rgb"], mx1, my1)
                STATE["m2"] = cached_measure(corr1, STATE["mono8"], key2, 10,
                                             m1["H"], p)
                STATE["m2_key"] = key2
    return jsonify(ok=True, n_rows=int(len(m1["y"])), ninl=int(m1["ninl"]),
                   reg_rms=round(float(m1["reg_rms"]), 2),
                   median_mad=round(float(np.median(m1["mad"])), 2))


@app.route("/preview", methods=["POST"])
def preview_ep():
    d, p = params_from(request)
    with LOCK:
        if STATE["m1"] is None:
            return jsonify(error="measure first"), 400
        rgb = STATE["rgb"]
        H0 = rgb.shape[0]
        final, dx1, dy1 = render_correction(p)
        # metrics
        before = condition(STATE["m1"], H0, p)
        b_rms = (float(np.std(before[0])), float(np.std(before[1])))
        a_rms = None
        if STATE["m2"] is not None and p["passes"] >= 2:
            after = condition(STATE["m2"], H0, p)
            a_rms = (float(np.std(after[0])), float(np.std(after[1])))
        # zoom crops around strongest wobble
        yc = int(np.argmax(np.abs(dx1)))
        y0 = int(np.clip(yc - 350, 0, H0 - 700))
        x0 = rgb.shape[1] // 2 - 450
        crop_b = rgb[y0:y0 + 700, x0:x0 + 900]
        crop_a = final[y0:y0 + 700, x0:x0 + 900]
        sep = np.full((700, 8, 3), 40, np.uint8)
        zoom = np.hstack([crop_b, sep, crop_a])
        # signal for plot (every 8th row)
        rr = np.arange(0, H0, 8)
        sig = dict(y=rr.tolist(),
                   dx=np.round(dx1[rr], 2).tolist(),
                   dy=np.round(dy1[rr], 2).tolist())
    return jsonify(
        before=jpg64(rgb, 1100), after=jpg64(final, 1100),
        zoom=jpg64(zoom, 1100), zoom_row=yc,
        signal=sig,
        metrics=dict(before_rms_dx=round(b_rms[0], 2), before_rms_dy=round(b_rms[1], 2),
                     after_rms_dx=None if a_rms is None else round(a_rms[0], 2),
                     after_rms_dy=None if a_rms is None else round(a_rms[1], 2)))


@app.route("/save", methods=["POST"])
def save_ep():
    d, p = params_from(request)
    with LOCK:
        if STATE["m1"] is None:
            return jsonify(error="measure first"), 400
        final, dx1, dy1 = render_correction(p)
        cap = STATE["cap"]
        rgb_path, _ = PAIRS[cap]
        os.makedirs(OUT_DIR, exist_ok=True)
        out = os.path.join(OUT_DIR, os.path.basename(rgb_path))
        jpeg_meta.imwrite_with_meta(out, final, rgb_path, quality=p["quality"])
        side = dict(capture=cap, params=p, saved=time.strftime("%Y-%m-%d %H:%M:%S"))
        with open(out.replace(".JPG", "_ui.json"), "w") as f:
            json.dump(side, f, indent=1)
    return jsonify(ok=True, path=out)


def batch_worker(p):
    BATCH.update(running=True, stop=False, done=0,
                 total=len(PAIRS), log=[])
    for cap in sorted(PAIRS):
        if BATCH["stop"]:
            break
        try:
            rgb_path, tif_path = PAIRS[cap]
            out = os.path.join(OUT_DIR, os.path.basename(rgb_path))
            if os.path.exists(out):
                BATCH["log"].append(f"{cap:04d} skipped")
            else:
                rgb, mono8 = xband.load_pair(rgb_path, tif_path)
                H0 = rgb.shape[0]
                m1 = mw.measure(rgb, mono8, BIAS, block_h=p["block_h"],
                                step_y=p["step_y"], step_x=p["step_x"],
                                search=p["search"], min_score=p["min_score"])
                dx1, dy1 = condition(m1, H0, p)
                if p["passes"] >= 2:
                    mx1, my1 = dc.build_remap_rows(rgb.shape, dx1, dy1)
                    corr1 = dc.correct_image(rgb, mx1, my1)
                    m2 = mw.measure(corr1, mono8, BIAS, block_h=p["block_h"],
                                    step_y=p["step_y"], step_x=p["step_x"],
                                    search=10, min_score=p["min_score"],
                                    H_full=m1["H"])
                    dx2, dy2 = condition(m2, H0, p)
                    mx, my = compose_maps(rgb.shape, dx1, dy1, dx2, dy2)
                else:
                    mx, my = dc.build_remap_rows(rgb.shape, dx1, dy1)
                final = dc.correct_image(rgb, mx, my)
                os.makedirs(OUT_DIR, exist_ok=True)
                jpeg_meta.imwrite_with_meta(out, final, rgb_path, quality=p["quality"])
                BATCH["log"].append(f"{cap:04d} ok rms dx {np.std(dx1):.2f}")
        except Exception as e:  # noqa: BLE001
            BATCH["log"].append(f"{cap:04d} FAILED {e}")
        BATCH["done"] += 1
    BATCH["running"] = False


@app.route("/batch", methods=["POST"])
def batch_ep():
    if BATCH["running"]:
        return jsonify(error="batch already running"), 400
    _, p = params_from(request)
    threading.Thread(target=batch_worker, args=(p,), daemon=True).start()
    return jsonify(ok=True)


@app.route("/batch_status")
def batch_status():
    return jsonify(running=BATCH["running"], done=BATCH["done"],
                   total=BATCH["total"], log=BATCH["log"][-12:])


@app.route("/batch_stop", methods=["POST"])
def batch_stop():
    BATCH["stop"] = True
    return jsonify(ok=True)


PAGE = """<!doctype html>
<html><head><meta charset="utf-8"><title>Sequoia Jello Restore</title>
<style>
 :root{color-scheme:dark}
 body{margin:0;font:14px/1.45 system-ui,Segoe UI,sans-serif;background:#14161a;color:#dde3ea;display:flex}
 #side{width:320px;min-width:320px;padding:14px;background:#1b1f26;height:100vh;overflow-y:auto;box-sizing:border-box}
 #main{flex:1;padding:14px;height:100vh;overflow-y:auto;box-sizing:border-box}
 h1{font-size:16px;margin:0 0 10px}
 label{display:block;margin:10px 0 2px;color:#9fb0c3;font-size:12px}
 select,input[type=number]{width:100%;background:#242a33;color:#dde3ea;border:1px solid #333c48;border-radius:6px;padding:5px}
 input[type=range]{width:100%}
 .val{float:right;color:#7ee2a8}
 button{background:#2f6fed;color:#fff;border:0;border-radius:6px;padding:8px 12px;margin:8px 6px 0 0;cursor:pointer;font-weight:600}
 button.gray{background:#3a4250}
 button:disabled{opacity:.45;cursor:default}
 #status{margin-top:10px;padding:8px;background:#242a33;border-radius:6px;font-size:12px;min-height:34px;white-space:pre-wrap}
 .metrics{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin-top:10px;font-size:12px}
 .metrics div{background:#242a33;border-radius:6px;padding:6px}
 .m b{color:#7ee2a8}
 #cmp{position:relative;user-select:none;max-width:1100px}
 #cmp img{display:block;width:100%;border-radius:8px}
 #imgA{position:absolute;top:0;left:0;clip-path:inset(0 50% 0 0)}
 #divider{position:absolute;top:0;bottom:0;width:3px;background:#7ee2a8;left:50%;cursor:ew-resize}
 #divider:after{content:'\\25C0 \\25B6';position:absolute;top:8px;left:-22px;background:#7ee2a8;color:#10131a;border-radius:6px;padding:1px 5px;font-size:11px}
 .lbl{position:absolute;top:8px;font-weight:700;font-size:13px;background:#0009;border-radius:6px;padding:2px 8px}
 canvas{background:#1b1f26;border-radius:8px;margin-top:10px;max-width:1100px;width:100%}
 h2{font-size:13px;color:#9fb0c3;margin:16px 0 6px}
 img.zoom{max-width:1100px;width:100%;border-radius:8px}
 .spin{display:inline-block;width:14px;height:14px;border:2px solid #7ee2a8;border-top-color:transparent;border-radius:50%;animation:r 0.8s linear infinite;vertical-align:-2px;margin-right:6px}
 @keyframes r{to{transform:rotate(360deg)}}
</style></head><body>
<div id="side">
 <h1>Sequoia RGB jello restore</h1>
 <label>Capture</label><select id="capture"></select>
 <label>Passes <span class="val" id="v_passes">2</span></label>
 <input type="range" id="passes" min="1" max="2" step="1" value="2">
 <h2>Measurement (cached, ~20-40 s)</h2>
 <label>Block height (rows) <span class="val" id="v_block_h">24</span></label>
 <input type="range" id="block_h" min="16" max="32" step="8" value="24">
 <label>Search (px) <span class="val" id="v_search">24</span></label>
 <input type="range" id="search" min="12" max="40" step="4" value="24">
 <label>Min match score <span class="val" id="v_min_score">0.30</span></label>
 <input type="range" id="min_score" min="0.20" max="0.50" step="0.05" value="0.30">
 <h2>Signal conditioning (instant)</h2>
 <label>Trend cutoff (rows) <span class="val" id="v_trend_cutoff">500</span></label>
 <input type="range" id="trend_cutoff" min="200" max="1500" step="50" value="500">
 <label>Noise sigma (rows) <span class="val" id="v_noise_sigma">5</span></label>
 <input type="range" id="noise_sigma" min="2" max="12" step="1" value="5">
 <label>Gain <span class="val" id="v_gain">1.00</span></label>
 <input type="range" id="gain" min="0.8" max="1.5" step="0.05" value="1.0">
 <label>Max shift (px) <span class="val" id="v_max_shift">30</span></label>
 <input type="range" id="max_shift" min="10" max="60" step="5" value="30">
 <label>MAD threshold (px) <span class="val" id="v_mad_thresh">6</span></label>
 <input type="range" id="mad_thresh" min="3" max="12" step="1" value="6">
 <label>Strength <span class="val" id="v_strength">1.00</span></label>
 <input type="range" id="strength" min="0" max="1.5" step="0.05" value="1.0">
 <label>JPEG quality <span class="val" id="v_quality">95</span></label>
 <input type="range" id="quality" min="85" max="100" step="1" value="95">
 <div>
  <button id="btnMeasure">Measure</button>
  <button id="btnPreview" disabled>Preview</button>
  <button id="btnSave" class="gray" disabled>Save full-res</button>
 </div>
 <div>
  <button id="btnBatch" class="gray">Batch all</button>
  <button id="btnStop" class="gray">Stop batch</button>
 </div>
 <div id="status">Pick a capture, press Measure.</div>
 <div class="metrics" id="metrics"></div>
</div>
<div id="main">
 <div id="cmp" style="display:none">
   <img id="imgB"><img id="imgA">
   <div id="divider"></div>
   <span class="lbl" style="left:8px">CORRECTED</span>
   <span class="lbl" style="right:8px">ORIGINAL</span>
 </div>
 <h2 id="zoomh" style="display:none">2x zoom at strongest wobble (left: original, right: corrected)</h2>
 <img class="zoom" id="imgZ" style="display:none">
 <h2 id="sigh" style="display:none">Conditioned correction signals dx(y) green / dy(y) blue</h2>
 <canvas id="plot" width="1100" height="200" style="display:none"></canvas>
</div>
<script>
const $=id=>document.getElementById(id);
const sliders=["passes","block_h","search","min_score","trend_cutoff","noise_sigma","gain","max_shift","mad_thresh","strength","quality"];
sliders.forEach(k=>{const el=$(k);const show=()=>$("v_"+k).textContent=(+el.value).toFixed(k=="gain"||k=="strength"?2:(k=="min_score"?2:0));el.oninput=show;show();});
function params(){const p={capture:+$("capture").value};sliders.forEach(k=>p[k]=+$(k).value);return p}
async function api(path,body){const r=await fetch(path,{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify(body)});if(!r.ok){throw new Error((await r.json()).error||r.status)}return r.json()}
function busy(msg){$("status").innerHTML='<span class="spin"></span>'+msg}
function done(msg){$("status").textContent=msg}
async function loadCaps(){const caps=await(await fetch("/captures")).json();$("capture").innerHTML=caps.map(c=>`<option value="${c}">${String(c).padStart(4,"0")}</option>`).join("")}
loadCaps();
$("capture").onchange=()=>{$("btnPreview").disabled=true;$("btnSave").disabled=true;done("Capture changed - press Measure.")};
$("btnMeasure").onclick=async()=>{
 try{busy("Measuring vs global-shutter RED band (cached after first run)...");
  const r=await api("/measure",params());
  done(`Measured: ${r.n_rows} rows, ${r.ninl} inliers, reg rms ${r.reg_rms}px, median MAD ${r.median_mad}px`);
  $("btnPreview").disabled=false;$("btnSave").disabled=false;preview();
 }catch(e){done("Measure failed: "+e.message)}};
async function preview(){
 try{busy("Rendering preview...");
  const r=await api("/preview",params());
  $("imgB").src=r.before;$("imgA").src=r.after;$("cmp").style.display="block";
  $("imgZ").src=r.zoom;$("imgZ").style.display="block";$("zoomh").style.display="block";
  const m=r.metrics;
  $("metrics").innerHTML=
   `<div>wobble dx<br><b>${m.before_rms_dx} px</b> -> <b>${m.after_rms_dx??"n/a"}</b></div>`+
   `<div>wobble dy<br><b>${m.before_rms_dy} px</b> -> <b>${m.after_rms_dy??"n/a"}</b></div>`;
  drawSig(r.signal);$("plot").style.display="block";$("sigh").style.display="block";
  done("Preview ready (divider: drag; after = left side). Zoom row "+r.zoom_row);
 }catch(e){done("Preview failed: "+e.message)}}
$("btnPreview").onclick=preview;
$("btnSave").onclick=async()=>{try{busy("Saving full resolution...");const r=await api("/save",params());done("Saved: "+r.path)}catch(e){done("Save failed: "+e.message)}};
$("btnBatch").onclick=async()=>{try{await api("/batch",params());poll()}catch(e){done("Batch: "+e.message)}};
$("btnStop").onclick=()=>api("/batch_stop",{});
async function poll(){const s=await(await fetch("/batch_status")).json();
 done(`Batch ${s.done}/${s.total}${s.running?" (running)":" (done)"}\\n`+s.log.join("\\n"));
 if(s.running)setTimeout(poll,3000)}
function drawSig(sig){const c=$("plot"),g=c.getContext("2d");g.clearRect(0,0,c.width,c.height);
 const H=Math.max(...sig.y),amp=Math.max(5,...sig.dx.map(Math.abs),...sig.dy.map(Math.abs));
 g.strokeStyle="#333c48";g.beginPath();g.moveTo(0,100);g.lineTo(c.width,100);g.stroke();
 const draw=(arr,col)=>{g.strokeStyle=col;g.beginPath();
  sig.y.forEach((y,i)=>{const px=y/H*c.width,py=100-arr[i]/amp*90;i?g.lineTo(px,py):g.moveTo(px,py)});g.stroke()};
 draw(sig.dx,"#7ee2a8");draw(sig.dy,"#6db4f5");
 g.fillStyle="#9fb0c3";g.font="11px sans-serif";g.fillText("+"+amp.toFixed(0)+"px",4,12);g.fillText("-"+amp.toFixed(0)+"px",4,196)}
/* divider drag */
(()=>{const cmp=$("cmp"),dv=$("divider"),a=$("imgA");let drag=false;
 const set=x=>{const r=cmp.getBoundingClientRect();let f=(x-r.left)/r.width;f=Math.max(0.02,Math.min(0.98,f));
  dv.style.left=(f*100)+"%";a.style.clipPath=`inset(0 ${100-f*100}% 0 0)`};
 dv.onpointerdown=e=>{drag=true;dv.setPointerCapture(e.pointerId)};
 window.addEventListener("pointermove",e=>{if(drag)set(e.clientX)});
 window.addEventListener("pointerup",()=>drag=false);
 cmp.addEventListener("click",e=>{if(e.target!==dv)set(e.clientX)});})();
</script></body></html>"""


@app.route("/")
def index():
    return PAGE


if __name__ == "__main__":
    print("Sequoia jello restore UI -> http://127.0.0.1:5059")
    app.run(host="127.0.0.1", port=5059, threaded=True)
