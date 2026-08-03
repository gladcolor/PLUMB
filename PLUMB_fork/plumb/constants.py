"""Camera constants for the Parrot Sequoia (PLUMB pipeline).

All values are either read from the camera's own metadata (and frozen here
for convenience) or taken from the Pix4D calibration reports of the campaign.
See the paper, Section 3.3 and Appendix A, for provenance.
"""

import numpy as np

# ---------------------------------------------------------------- RGB camera
RGB_W, RGB_H = 4608, 3456              # rolling-shutter RGB sensor, px
RGB_FOCAL_PX = 3594.8                  # perspective focal length, px
RGB_PRINCIPAL_PX = (2285.1, 1712.9)    # principal point (cx, cy), px

#: Brown-Conrady distortion of the RGB lens (XMP Camera:PerspectiveDistortion)
RGB_DIST = np.array([0.187579625, -0.498057261,
                     -0.000493436, -0.000061412, 0.41191994])

#: rolling-shutter line readout time (XMP Camera:LineReadoutTime, 47500 ns)
TAU_LINE_US = 47.5
READOUT_MS = TAU_LINE_US * RGB_H / 1000.0     # ~164 ms for the full frame

# ------------------------------------------------------- global-shutter bands
MONO_W, MONO_H = 1280, 960             # GRE/RED/REG/NIR sensors, px

#: mono fisheye model (Pix4D calibrated_camera_parameters, RED band):
#: r(theta) = f * (theta + a3*theta^3 + a5*theta^5), then the analytic
#: warp in pipeline.mono_pinhole_maps() resamples it to the RGB pinhole.
MONO_F = 952.2                         # effective tan-projection focal, px
MONO_CX, MONO_CY = 657.97, 470.90      # mono principal point, px
MONO_A3, MONO_A5 = 0.008435, -0.144486

# ------------------------------------------------------------- measurement
#: horizontal measurement zones (Section 4.6): centres, collect radius,
#: triangular blend half-width, all in RGB pixels.
ZONE_CENTRES = np.array([576.0, 1728.0, 2880.0, 4032.0])
ZONE_COLLECT = 864.0
ZONE_BLEND = 1152.0

#: neighbour-frame corner patch (Section 4.5): the fisheye reference is
#: unusable where its resolution ratio drops below RES_RATIO_MIN; chains from
#: a registered neighbouring capture are admitted there at reduced weight.
RES_RATIO_MIN = 0.19
NEIGHBOR_WEIGHT = 0.4

#: block-NCC fallback guards (Section 4.6): a block-only row must be bounded
#: and corroborated, otherwise interpolation can stretch one bad value into a
#: fabricated full-width oscillation (see docs/CASE_STUDY_F6-0077.md).
BLOCK_MAX_ABS_DX = 12.0
BLOCK_CORROBORATION_ROWS = 24
BLOCK_CORROBORATION_TOL = 4.0

# ------------------------------------------------------------- conditioning
#: safety smoothing of the per-row correction signal (Section 4.7): a light
#: Gaussian low-pass, in rows, that removes the sub-pixel edge-match noise
#: before it is warped into the image (otherwise it aliases along the corrected
#: edges). The jello band period is 91-135 rows, far slower, so it is left
#: untouched. Applied by chains.smooth_correction().
CORRECTION_SMOOTH_ROWS = 3.0
