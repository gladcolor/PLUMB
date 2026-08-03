"""Index a Sequoia capture folder by capture number.

Filenames look like IMG_260620_130044_0005_RGB.JPG; the HHMMSS field can
differ between the RGB and the mono TIFs of the same capture (the RGB exposure
is ~77 ms later and can cross a second boundary), so files must be paired by
the capture-number field, not by name prefix.
"""

from __future__ import annotations

import glob
import os
import re

BANDS = ("RGB", "GRE", "RED", "REG", "NIR")
_PAT = re.compile(r"IMG_(\d{6})_(\d{6})_(\d{4})_([A-Z]{3})\.(JPG|TIF)$", re.I)


def index_captures(folder: str) -> dict:
    """{capture_number(int): {band: path}} for all Sequoia files in folder."""
    caps: dict[int, dict] = {}
    for p in glob.glob(os.path.join(folder, "IMG_*.*")):
        m = _PAT.search(os.path.basename(p))
        if not m:
            continue
        num = int(m.group(3))
        caps.setdefault(num, {})[m.group(4).upper()] = p
    return caps


def rgb_tif_pairs(folder: str, band: str = "RED"):
    """[(capture_number, rgb_path, tif_path)] for captures having both."""
    out = []
    for num, files in sorted(index_captures(folder).items()):
        if "RGB" in files and band in files:
            out.append((num, files["RGB"], files[band]))
    return out
