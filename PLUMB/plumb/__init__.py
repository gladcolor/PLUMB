"""PLUMB — Per-Line Undistortion with Multispectral Bands.

Correcting vibration-induced rolling-shutter distortion ("jello") with the
camera's own global-shutter bands.

Quick start
-----------
>>> from plumb import restore_capture
>>> result = restore_capture("sample_data/1782135118491_remote", 77,
...                          out_jpg="restored_0077.JPG")

Package map (stage numbers follow the paper, Section 4 / Figure 6):
    constants   camera numbers and pipeline parameters, with provenance
    dataset     pair a capture's RGB JPG with its band TIFs
    pipeline    stages 0-7 as functions + restore_capture() orchestrator
    chains      stage 3: per-row edge-chain extraction and detrending
    blocks      stage 4 fallback: block-NCC per-row measurement
    bandwarp    global mono->RGB registration used by `blocks`
    metadata    stage 7: JPEG metadata splicing
    gyro        decoder for the undocumented Camera:IMUAngularVelocity blob
    report      per-correction QC report (HTML + figures + JSON + CSV)
"""

from .pipeline import restore_capture  # noqa: F401

__version__ = "1.0.0"
