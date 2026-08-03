"""Tests: fast unit checks of the safety logic, plus one slow end-to-end run
on the bundled sample capture with pinned stage statistics.

    pytest tests/                 # fast tests only (~seconds)
    pytest tests/ --runslow       # + full end-to-end (~3 min)
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from plumb import chains, pipeline  # noqa: E402
from plumb.constants import CORRECTION_SMOOTH_ROWS  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SAMPLE = os.path.join(ROOT, "sample_data", "1782135118491_remote")


def test_smooth_correction_matches_inline():
    """The factored-out smoother is bit-for-bit the old inline g1d(dn, 3.0)."""
    from scipy.ndimage import gaussian_filter1d
    rng = np.random.default_rng(0)
    x = np.cumsum(rng.standard_normal(3456))
    assert np.allclose(chains.smooth_correction(x),
                       gaussian_filter1d(x, CORRECTION_SMOOTH_ROWS))


def test_smooth_correction_zero_is_identity():
    """sigma_rows=0 disables smoothing (returns the signal unchanged)."""
    x = np.array([1.0, -3.0, 2.0, 5.0])
    assert np.array_equal(chains.smooth_correction(x, 0.0), x)


def test_smooth_correction_denoises_but_keeps_jello():
    """Removes per-row noise while preserving the ~110-row jello band."""
    y = np.arange(3456)
    jello = 3.0 * np.sin(2 * np.pi * y / 110.0)          # in the wobble band
    rng = np.random.default_rng(1)
    noisy = jello + 0.4 * rng.standard_normal(y.size)     # sub-pixel match noise
    out = chains.smooth_correction(noisy)
    assert out.shape == noisy.shape
    assert np.std(out - jello) < 0.5 * np.std(noisy - jello)   # noise cut
    assert np.corrcoef(out, jello)[0, 1] > 0.98               # jello preserved


def test_dense_sig_slope_cap():
    """A lone spike in an otherwise flat signal must be slope-limited."""
    rd = np.full(pipeline.H0, np.nan)
    rd[1000:1200] = 0.0
    rd[1100] = 30.0
    sig = pipeline.dense_sig(rd, rd)
    assert np.all(np.abs(np.diff(sig)) <= 0.9 + 1e-6)


def test_dense_sig_no_evidence_is_zero():
    """No evidence anywhere -> zero correction, never a crash."""
    rd = np.full(pipeline.H0, np.nan)
    assert not pipeline.dense_sig(rd, rd).any()


def test_block_guard_drops_isolated_large_value(monkeypatch):
    """The F6-0077 failure: one +20 px block row with no corroboration must
    be discarded (magnitude + corroboration guards)."""
    row_du = np.full(pipeline.H0, np.nan)
    row_du[350] = -4.2   # a real chain row, 66 rows away — too far to corroborate

    def fake_measure(*a, **k):
        return {"y": np.array([284.0]), "dx": np.array([20.3]),
                "mad": np.array([1.0])}

    monkeypatch.setattr(pipeline.mw, "measure", fake_measure)
    out = pipeline.block_fallback(row_du, und=None,
                                  ref_red=np.zeros((960, 1280), np.uint8),
                                  verbose=False)
    assert np.isnan(out[284])


def test_block_guard_keeps_corroborated_pair(monkeypatch):
    row_du = np.full(pipeline.H0, np.nan)

    def fake_measure(*a, **k):
        return {"y": np.array([860.0, 884.0]), "dx": np.array([7.3, 3.8]),
                "mad": np.array([1.0, 1.0])}

    monkeypatch.setattr(pipeline.mw, "measure", fake_measure)
    out = pipeline.block_fallback(row_du, und=None,
                                  ref_red=np.zeros((960, 1280), np.uint8),
                                  verbose=False)
    assert out[860] == pytest.approx(7.3) and out[884] == pytest.approx(3.8)


@pytest.mark.slow
def test_end_to_end_sample_capture(tmp_path):
    """Full restoration of the bundled capture 0077. Stage statistics are
    pinned to the values published with the paper; pixel output must match
    the committed reference within JPEG re-encoding noise."""
    import cv2
    out = str(tmp_path / "restored_0077.JPG")
    r = pipeline.restore_capture(SAMPLE, 77, out_jpg=out, verbose=False,
                                 return_debug=True)
    n_samples = sum(len(v) for v in r["samples"].values())
    assert n_samples > 8000                       # 4-band pooling worked
    have = np.flatnonzero(np.isfinite(r["row_du"]))
    assert have.min() < 400 and have.max() > 3300  # near-full coverage span
    ref_path = os.path.join(ROOT, "sample_data", "expected",
                            "IMG_260622_133722_0077_RGB_restored.JPG")
    if os.path.exists(ref_path):
        flags = cv2.IMREAD_IGNORE_ORIENTATION | cv2.IMREAD_COLOR
        a = cv2.imread(out, flags).astype(np.int16)
        b = cv2.imread(ref_path, flags).astype(np.int16)
        assert float(np.abs(a - b).mean()) < 0.5   # JPEG-noise tolerance
