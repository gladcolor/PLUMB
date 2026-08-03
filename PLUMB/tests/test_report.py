"""Tests for the per-correction QC report (plumb.report).

    pytest tests/test_report.py            # fast unit checks
    pytest tests/test_report.py --runslow  # + full report build on the sample
"""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from plumb import chains, report  # noqa: E402

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
SAMPLE = os.path.join(ROOT, "sample_data", "1782135118491_remote")


# ----------------------------------------------------------- pure statistics
def test_num_nan_is_none():
    assert report._num(np.nan) is None
    assert report._num(np.inf) is None
    assert report._num(3.14159, 2) == 3.14


def test_dist_matches_numpy():
    a = np.array([-2.0, 0.0, 2.0, 4.0])
    d = report._dist(a, nd=4)
    assert d["n"] == 4
    assert d["min"] == -2.0 and d["max"] == 4.0
    assert d["ptp"] == 6.0
    assert d["mean"] == 1.0
    assert d["rms"] == pytest.approx(np.sqrt(np.mean(a * a)), abs=1e-3)


def test_dist_empty():
    assert report._dist(np.array([]))["n"] == 0


def test_spectrum_recovers_a_tone():
    fs = 1000.0
    t = np.arange(4096) / fs
    x = np.sin(2 * np.pi * 120.0 * t)
    f, amp = report._spectrum(x, 1.0 / fs)
    assert report._dominant(f, amp) == pytest.approx(120.0, abs=1.0)


def test_spectrum_too_short_is_empty():
    f, amp = report._spectrum(np.ones(4), 1e-3)
    assert f.size == 0 and amp.size == 0
    assert report._dominant(f, amp) is None


def test_dominant_flat_spectrum_is_none():
    """A zero-energy spectrum (e.g. a zero-coverage capture) must not publish a
    confident fake dominant frequency."""
    f = np.linspace(1.0, 500.0, 200)
    assert report._dominant(f, np.zeros_like(f)) is None


def test_pick_edge_tile_all_black_no_crash():
    """A near-black frame (no valid interior) must return a safe centred tile,
    not raise from np.percentile on an empty selection."""
    black = np.zeros((10, 10), np.float32)      # valid.any() is False
    c, r0 = report._pick_edge_tile(black, None, 90, 560)
    assert 0 <= c < report.RGB_W
    assert 0 <= r0 <= report.RGB_H - 560


# ---------------------------------------------------- interactive + campaign
def test_viewer_section_self_contained():
    """The before/after viewer must inline everything (no unresolved template
    slots, no external URLs) and reproduce the zone-blend readout in JS."""
    und = np.zeros((20, 30, 3), np.uint8)
    corr = np.zeros((20, 30, 3), np.uint8)
    sigs = [np.zeros(report.RGB_H) for _ in range(4)]
    html = report._viewer_section(und, corr, sigs, viewer_px=64)
    assert "__BEFORE__" not in html and "__ZONES__" not in html   # all replaced
    assert "data:image/jpeg;base64," in html
    assert "http://" not in html and "https://" not in html       # no external assets
    assert "ba-before" in html and "shiftAt" in html


def test_save_intermediates_roundtrip(tmp_path):
    debug = dict(
        row_du=np.arange(50.0), row_z=np.zeros((4, 50)),
        sigs=np.ones((4, 50)), veg=np.zeros((8, 8)),
        samples={5.0: np.array([[1.0, np.nan, 0.5, 100.0]])},
        chain_diag=[dict(band="RED", ys=np.arange(3.0), xs=np.full(3, 10.0),
                         du_raw=np.ones(3), trend=np.zeros(3), resid=np.ones(3),
                         w=np.ones(3))])
    p = str(tmp_path / "intermediates.npz")
    report._save_intermediates(p, debug, None)
    z = np.load(p, allow_pickle=False)
    assert "sigs" in z and "chain_du_raw" in z and "sample_x" in z
    assert z["chain_du_raw"].size == 3 and z["sample_x"][0] == 100.0


def test_build_index_positions_and_links(tmp_path):
    """build_index must find reports, link each, and report the lat/lon extent."""
    def mk(sub, flight, num, lat, lon):
        d = tmp_path / sub
        d.mkdir(parents=True)
        (d / "thumb.jpg").write_bytes(b"\xff\xd8\xff\xd9")   # existence is enough
        json.dump({"capture": {"flight": flight, "number": num,
                               "lat": lat, "lon": lon, "alt_m": 1700.0},
                   "correction": {"peak_to_peak_px": 12.0},
                   "coverage": {"coverage_fraction": 0.6}},
                  open(d / "report.json", "w"))
    mk("fa/report_0001", "fa", 1, 9.3810, 42.7770)
    mk("fb/report_0002", "fb", 2, 9.3840, 42.7795)
    out = report.build_index(str(tmp_path), verbose=False)
    assert out and os.path.exists(out)
    html = open(out, encoding="utf-8").read()
    assert "fa/report_0001/report.html" in html
    assert "fb/report_0002/report.html" in html
    assert "2 captures" in html and "located" in html


# --------------------------------------- collect_chains must be OBSERVATIONAL
def _synthetic_chain_samples(offset=5.0):
    """One vertical edge (constant column) whose du is an offset + a wobble."""
    ys = np.arange(0, 220)
    du = offset + 3.0 * np.sin(2 * np.pi * ys / 50.0)
    return {float(y): np.array([[du[i], np.nan, 1.0, 100.0]])
            for i, y in enumerate(ys)}, du


def test_collect_chains_does_not_change_output():
    """chain_detrend must return identical samples whether or not the
    diagnostics accumulator is passed (the report change is purely additive)."""
    smp, _ = _synthetic_chain_samples()
    out_off = chains.chain_detrend(smp, min_len_rows=40, step_y=1)
    cc = []
    out_on = chains.chain_detrend(smp, min_len_rows=40, step_y=1,
                                  collect_chains=cc)
    assert out_off.keys() == out_on.keys()
    for y in out_off:
        assert np.array_equal(out_off[y], out_on[y], equal_nan=True)
    assert len(cc) == 1                       # the single synthetic edge


def test_collect_chains_records_du_trend_residual():
    smp, du = _synthetic_chain_samples(offset=5.0)
    cc = []
    chains.chain_detrend(smp, min_len_rows=40, step_y=1, collect_chains=cc)
    d = cc[0]
    assert np.allclose(d["resid"], d["du_raw"] - d["trend"])   # exact identity
    # the edge's ~5 px offset lands in the (smooth) trend, so the residual is
    # far more centred and much smoother row-to-row than the raw du
    assert abs(d["resid"].mean()) < 0.4 * abs(d["du_raw"].mean())
    assert np.std(np.diff(d["trend"])) < 0.2 * np.std(np.diff(d["du_raw"]))


# ------------------------------------------------- empty / degenerate figures
def test_distribution_figure_survives_no_chains():
    import matplotlib
    matplotlib.use("Agg")
    fig = report._fig_distributions([])       # must not raise
    assert fig is not None


# ------------------------------------------------------------- end-to-end
@pytest.mark.slow
def test_report_build_end_to_end(tmp_path):
    """Build the full report on the bundled capture and check the artifacts
    and the internal consistency of the statistics."""
    from plumb import restore_capture
    rdir = str(tmp_path / "qc")
    restore_capture(SAMPLE, 77, report_dir=rdir, verbose=False)

    for name in ("report.html", "report.json", "rows.csv",
                 "fig_correction.png", "fig_distributions.png",
                 "fig_coverage.png", "fig_before_after.png",
                 "fig_vibration.png"):
        assert os.path.exists(os.path.join(rdir, name)), name

    stats = json.load(open(os.path.join(rdir, "report.json"), encoding="utf-8"))

    # residual is exactly du - trend, so their means must subtract
    m = stats["measurement"]
    assert (m["residual"]["mean"] ==
            pytest.approx(m["du_raw"]["mean"] - m["trend"]["mean"], abs=0.02))
    assert m["n_samples"] > 5000

    cov = stats["coverage"]
    assert 0.0 <= cov["coverage_fraction"] <= 1.0
    assert 0.0 <= cov["vegetation_fraction"] <= 1.0

    cor = stats["correction"]
    assert cor["max_abs_slope_px_per_row"] <= 0.9 + 1e-6      # slope cap holds

    vib = stats["vibration"]
    assert vib is not None
    # honesty guard: the dominant must be a real band peak, not the magnitude-
    # rectification harmonic (which would sit near 2x the per-axis dominant)
    ax_dom = vib["per_axis"]["wx"]["dominant_hz"]
    assert vib["gyro_dominant_hz"] < 1.7 * ax_dom

    # rows.csv has a header + one line per image row
    with open(os.path.join(rdir, "rows.csv"), encoding="utf-8") as f:
        n_lines = sum(1 for _ in f)
    assert n_lines == report.RGB_H + 1
