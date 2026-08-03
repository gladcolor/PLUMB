"""Optional learned edge maps (TEED, 58K-param CNN) as an extra evidence
source for chain extraction. Enabled with PLUMB_EDGE=teed; requires torch+CUDA
and a TEED checkout (PLUMB_TEED_DIR, default d:/tmp/edge_models/TEED).

Benchmarked 2026-07-19 against Sobel / PiDiNet / SAUGE(SAM-ViT-B) on c11 hard
crops: TEED was the only learned model whose edges stay thin and detectable on
the blurred 3.6x-upsampled band references, and its matched-candidate row
jitter halves Sobel's on dark walls / corrugation (1.6-1.8 vs 2.5-3.2 px).
"""
import glob
import os

import cv2
import numpy as np

_net = None
_muge = None
_MEAN = np.array([104.007, 116.669, 122.679], np.float32)


def _load():
    global _net
    if _net is None:
        import sys
        import torch
        d = os.environ.get("PLUMB_TEED_DIR", r"d:\tmp\edge_models\TEED")
        if d not in sys.path:
            sys.path.insert(0, d)
        from ted import TED
        cks = sorted(glob.glob(os.path.join(d, "checkpoints", "BIPED", "*",
                                            "*_model.pth")),
                     key=lambda p: int(os.path.basename(p).split("_")[0]))
        _net = TED().cuda().eval()
        _net.load_state_dict(torch.load(cks[-1], map_location="cuda",
                                        weights_only=False))
    return _net


def edge_map(img, tile: int = 1536, overlap: int = 64,
             mode: str | None = None) -> np.ndarray:
    """Full-resolution edge map (float32, [0,1]) from the named source:
    'teed' (default), 'muge', 'gabor' (oriented odd-Gabor bank), or 'pc'
    (Kovesi phase congruency). `mode` overrides PLUMB_EDGE (the env var may
    hold a '+'-separated ensemble list; callers pass one name at a time).
    Accepts BGR uint8 or single-channel uint8."""
    mode = mode or os.environ.get("PLUMB_EDGE", "teed")
    if mode == "gabor":
        g = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img).astype(np.float32)
        r = None
        for deg in (-15, 0, 15):
            k = cv2.getGaborKernel((31, 31), 4.0, np.deg2rad(deg), 8.0, 0.35,
                                   np.pi / 2, cv2.CV_32F)
            k -= k.mean()
            a = np.abs(cv2.filter2D(g, cv2.CV_32F, k))
            r = a if r is None else np.maximum(r, a)
        return np.clip(r / max(np.percentile(r, 99.5), 1e-6), 0, 1)
    if mode == "pc":
        from phasepack import phasecong
        g = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img).astype(np.float64)
        M = phasecong(g, nscale=4, norient=6, minWaveLength=3, mult=2.1,
                      sigmaOnf=0.55)[0]
        return np.clip(M / max(np.percentile(M, 99.5), 1e-6), 0, 1).astype(np.float32)
    if mode == "muge":
        global _muge
        import sys
        import torch as _t
        d = os.environ.get("PLUMB_EDGEMODELS_DIR", r"d:\tmp\edge_models")
        if d not in sys.path:
            sys.path.insert(0, d)
        import run_muge as _rm
        if _muge is None:
            _muge = _rm.build_model(_t.device("cuda"))
        rgb = (cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2
               else cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).astype(np.float32) / 255.0
        prob, _sigma = _rm.infer_image(_muge, rgb, _t.device("cuda"))
        return prob.astype(np.float32)
    import torch
    net = _load()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    im = img.astype(np.float32) - _MEAN
    H, W = im.shape[:2]
    out = np.zeros((H, W), np.float32)
    wsum = np.zeros((H, W), np.float32)
    step = tile - 2 * overlap
    for y0 in range(0, H, step):
        for x0 in range(0, W, step):
            y1, x1 = min(H, y0 + tile), min(W, x0 + tile)
            ya, xa = max(0, y1 - tile), max(0, x1 - tile)
            t = im[ya:y1, xa:x1]
            th, tw = t.shape[:2]
            ph, pw = (16 - th % 16) % 16, (16 - tw % 16) % 16
            if ph or pw:
                t = cv2.copyMakeBorder(t, 0, ph, 0, pw, cv2.BORDER_REFLECT)
            with torch.inference_mode():
                pr = net(torch.from_numpy(t.transpose(2, 0, 1))[None].cuda())
            em = torch.sigmoid(pr[-1])[0, 0, :th, :tw].cpu().numpy()
            out[ya:y1, xa:x1] += em
            wsum[ya:y1, xa:x1] += 1.0
            if x1 >= W:
                break
        if y1 >= H:
            break
    return out / np.maximum(wsum, 1e-6)
