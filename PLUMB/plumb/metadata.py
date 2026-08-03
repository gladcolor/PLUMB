"""Save corrected images as JPEG while preserving the original file's metadata
segments (EXIF with GPS, XMP with the camera/IMU tags) by splicing the APPn
segments from the source JPEG into the newly encoded one.

Photogrammetry software reads GPS/orientation from these tags, so the restored
RGB must keep them.
"""

from __future__ import annotations

import cv2
import numpy as np


def _iter_segments(buf: bytes):
    """Yield (marker, start, end) for each JPEG segment before the scan data."""
    assert buf[:2] == b"\xff\xd8"
    i = 2
    while i < len(buf) - 3:
        if buf[i] != 0xFF:
            break
        marker = buf[i + 1]
        if marker == 0xD8 or 0xD0 <= marker <= 0xD7:
            i += 2
            continue
        if marker == 0xDA:  # start of scan: stop
            return
        seglen = int.from_bytes(buf[i + 2 : i + 4], "big")
        yield marker, i, i + 2 + seglen
        i += 2 + seglen


def _app_segments(buf: bytes) -> bytes:
    """All APP0..APP15 + COM segments of a JPEG, concatenated."""
    out = bytearray()
    for marker, s, e in _iter_segments(buf):
        if 0xE0 <= marker <= 0xEF or marker == 0xFE:
            out += buf[s:e]
    return bytes(out)


def _strip_app(buf: bytes) -> tuple[bytes, int]:
    """Return (header_without_app_segments_end_offset) split point after SOI."""
    keep = bytearray(b"\xff\xd8")
    i = 2
    for marker, s, e in _iter_segments(buf):
        if not (0xE0 <= marker <= 0xEF or marker == 0xFE):
            keep += buf[s:e]
        i = e
    return bytes(keep), i


def imwrite_with_meta(out_path: str, img: np.ndarray, src_jpeg_path: str,
                      quality: int = 95):
    """Encode img as JPEG and splice in all APP/COM segments from src."""
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    if not ok:
        raise IOError("JPEG encode failed")
    enc = enc.tobytes()
    src = open(src_jpeg_path, "rb").read()
    app = _app_segments(src)
    # inject the source APP/COM segments right after the SOI marker
    out = enc[:2] + app + enc[2:]
    with open(out_path, "wb") as f:
        f.write(out)
