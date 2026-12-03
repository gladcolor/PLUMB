# PLUMB — Per-Line Undistortion with Multispectral Bands

Correcting vibration-induced rolling-shutter distortion ("jello") in hybrid
multispectral cameras, using the camera's **own global-shutter bands** as the
geometric reference. No gyroscope
synchronisation, no calibration targets, no ground control, no training data,
no video — the reference sensor already ships inside the camera.

![before / after](docs/before_after.jpg)

*A compound wall in raw Parrot Sequoia RGB (left) and after PLUMB (right).
Sample capture included in this repository — reproduce this exact image with
one command below.*

## The problem

![jello artefact in raw RGB](docs/symptom.jpg)

*Three crops of raw Sequoia RGB (3 m scale bar). Walls, roof sheets and fences
that are straight on the ground come out as waves.*

## The idea in one paragraph

Cameras like the Parrot Sequoia pair a high-resolution **rolling-shutter**
RGB sensor with four **global-shutter** narrow-band sensors on one rigid
body, fired by one trigger. Airframe vibration (~178 Hz here) makes the RGB
rows sway during the 164 ms readout — straight walls become waves of up to
±15 px. But the global-shutter bands photograph the same scene at the same
instant with frozen geometry: warped into the RGB camera's geometry, every
straight edge they contain is a local ruler. PLUMB measures the horizontal
offset between each wavy RGB edge and its straight reference row by row, and
applies that measurement — *without fitting any motion model*, because the
vibration is non-stationary within a frame and any compact model throws away
half to four-fifths of the signal (paper, Section 5.4).

![rolling-shutter RGB vs global-shutter RED band](docs/principle.jpg)

*The same scene at the same instant: the rolling-shutter RGB frame (left) is
wavy, the global-shutter RED band (right) is straight. That straight band is
the reference PLUMB measures against.*

![why the rows sway](docs/mechanism.png)

*Why waves: (a) the airframe vibrates through many cycles while the rows are
read out one after another over 164 ms; (b) each row therefore lands at a
different horizontal shift, a ripple with a period of about 103 rows in this
example; (c) the period law P = 1/(f·τℓ): the gyro-measured vibration band
(177–240 Hz) predicts the ripple periods measured in the images (91–135 rows).*

## How it works

![pipeline](docs/pipeline.png)

![edge-chain samples](docs/edge_chains.jpg)

*The measurement: sub-pixel edge-chain samples (yellow) followed row by row
along straight structures, 3,054 samples in this capture.*

## Results

![original vs restored, ten flights](docs/results_gallery.jpg)

*Original / restored crop pairs, one from each of the ten flights (F1–F10,
5 m scale bars). Black margins are areas with no source pixels after the
geometric correction.*

![per-capture evaluation](docs/quantitative.png)

*Per-row RMS displacement against the band reference for the 53-capture
evaluation sample in the paper: (a) every capture before and after, grouped by
flight; (b) restored vs original, where points below the dashed line improved.*

## Quick start

```bash
pip install -r requirements.txt

# restore the bundled sample capture (~3 min single-threaded)
python scripts/restore_one.py sample_data/1782135118491_remote 77 restored_0077.JPG

# ...and drop a self-contained QC report next to it (add a report folder)
python scripts/restore_one.py sample_data/1782135118491_remote 77 restored_0077.JPG report_0077/

# a whole campaign, 8 processes, resumable
python scripts/restore_batch.py --root /path/to/flights --out /path/to/restored

# ...with a QC report per capture + a lat/lon cover page (index.html)
python scripts/restore_batch.py --root /path/to/flights --out /path/to/restored --report
```

Or from Python:

```python
from plumb import restore_capture
result = restore_capture("sample_data/1782135118491_remote", 77,
                         out_jpg="restored_0077.JPG", return_debug=True)
# result["corrected"], result["row_du"], result["sigs"], ... every intermediate

# ...or generate the QC report while restoring
restore_capture("sample_data/1782135118491_remote", 77,
                out_jpg="restored_0077.JPG", report_dir="report_0077/")
```

## QC report — check every correction

Pass `report_dir=` (or a fourth CLI argument) and each restored capture gets a
self-contained folder you can open to verify what the pipeline measured and did:

```
report_0077/
  report.html        one page — figures + an INTERACTIVE before/after viewer
  report.json        every statistic + GPS lat/lon (a machine-readable QC gate)
  rows.csv           the row-wise table (row_du, per-zone shift, coverage)
  intermediates.npz  ALL intermediate arrays (see below) — saved by default
  fig_*.png          the individual figures
  thumb.jpg          256-px thumbnail (used by the campaign cover page)
```

**Interactive, no server.** The top of the report is a synced **before/after**
viewer: drag to pan, scroll to zoom, both panes locked together so you can compare
the same detail in raw and corrected geometry; the readout shows the exact shift
PLUMB applied at the pixel under the cursor. Everything is inlined (embedded JPEGs +
JS) — just open `report.html`, no build step and no server. Below it, five
analytical sections: the **applied correction** (per-row shift + dense field); the
**measured displacement, trend and residual** distributions (*measure, don't
model*); **coverage** (rows/bands/zones, vegetation masked); the **airframe
vibration** the camera recorded — angular rate, integrated angle, and a
frequency-content cross-check against the correction; and a static **before/after**
zoom on the strongest scene edge. The gyro is an independent amplitude/frequency
witness only — its phase and axis are not calibrated to the image.

**All intermediates are saved by default** (`intermediates.npz`, `save_data=True`):
`row_du`, `row_z`, the four conditioned zone signals `sigs`, the vegetation mask,
the pooled edge `sample_*`, the per-chain `du_raw`/`trend`/`resid`, and the gyro
record. The dense `corrsig` field is *not* stored (≈64 MB/capture, exactly
reconstructable from `sigs`); pass `save_data=False` to skip the file entirely.

**Campaign cover page.** A batch run with `--report` writes `index.html` at the
output root: every capture's thumbnail placed at its GPS lat/lon (north up,
longitude scaled by cos(lat)), coloured by flight, each linking to its report.
Rebuild it any time without re-restoring:

```bash
python scripts/build_index.py /path/to/restored
```

## Walk through the method — the notebooks

Each notebook runs one stage of the pipeline on the bundled sample data and
visualises its intermediate results. Read them in order; together they are
the method section of the paper, executable.

| Notebook | Stage | What you will see |
|---|---|---|
| [01_problem_and_camera](notebooks/01_problem_and_camera.ipynb) | — | the jello artefact; the camera's hidden 1 kHz gyroscope decoded; the period law P = 1/(f·τℓ) verified |
| [02_band_registration](notebooks/02_band_registration.ipynb) | 1 | fisheye→pinhole analytic warp; SIFT tiepoints and RANSAC inliers; checkerboard overlay of reference vs RGB |
| [03_edge_chains](notebooks/03_edge_chains.ipynb) | 2–3 | vegetation mask; per-row edge matching; detrended chains overlaid on the image; the raw wobble samples |
| [04_aggregation_and_safety](notebooks/04_aggregation_and_safety.ipynb) | 4–5 | per-row/zone medians; the guarded block fallback (with the failure it prevents); conditioning: taper and slope cap |
| [05_correction_and_evaluation](notebooks/05_correction_and_evaluation.ipynb) | 6–7 | the dx(row, col) field; before/after crops; residual re-measurement showing the improvement |

```bash
jupyter lab notebooks/
```

## Repository map

```
plumb/               the package — stage numbers follow the paper (Sec. 4 / Fig. 6)
  constants.py         every camera number and threshold, with provenance
  pipeline.py          stages 0–7 as functions + restore_capture()
  chains.py            stage 3: edge-chain extraction (the measurement)
  blocks.py            stage 4 fallback: block-NCC row measurement
  bandwarp.py          global mono→RGB registration
  dataset.py           pair RGB JPG with band TIFs by capture number
  metadata.py          stage 7: JPEG metadata splicing
  gyro.py              decoder for the undocumented IMU blob in the XMP
  report.py            per-correction QC report (HTML + figures + JSON + CSV)
scripts/             command-line entry points (single capture / batch)
notebooks/           the method, executable step by step
sample_data/         3 consecutive Sequoia captures (+ expected output)
tests/               pytest; `--runslow` adds a full end-to-end check
docs/                README figures and the F6-0077 guard case study
```

## Reproducibility

- `tests/test_pipeline.py --runslow` restores the bundled capture and checks
  the stage statistics pinned from the paper (sample counts, coverage span)
  and the pixel output against `sample_data/expected/`.
- `tests/test_report.py` checks the report statistics and confirms the report
  hooks are purely observational — `chain_detrend` returns identical samples
  whether or not the diagnostics accumulator is passed.
- The batch runner is deterministic: same inputs → same outputs.
- All thresholds live in `plumb/constants.py` with provenance comments; there
  are no hidden knobs.

## Requirements

Python ≥ 3.10, NumPy, SciPy, OpenCV ≥ 4.8, Matplotlib + Jupyter for the
notebooks (`requirements.txt`). Optional: PyTorch + Kornia for the LoFTR
registration fallback (`LOFTR_RESCUE=1`, CUDA).

## Data

`sample_data/` contains three consecutive captures (RGB JPG + GRE/RED/REG/NIR
TIFs, ~34 MB) from the Jigjiga (Ethiopia) malaria larval-source-management
campaign described in the paper, sufficient to run every notebook and test
including the neighbour-frame corner patch. The full 1,591-capture campaign
is available from the authors under the data-sharing terms of the
surveillance programme.

## Citation

If you use PLUMB, please cite the paper (reference to be added on
publication):

> PLUMB: correcting vibration-induced rolling-shutter distortion with the
> camera's own global-shutter bands.
> *ISPRS Journal of Photogrammetry and Remote Sensing* (under review).

## License

MIT — see [LICENSE](LICENSE).
