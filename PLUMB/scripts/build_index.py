"""Build (or rebuild) the campaign cover page from existing per-capture reports.

    python scripts/build_index.py <out_dir>

Scans <out_dir> recursively for the report.json + thumb.jpg that each capture's
report folder contains, and writes <out_dir>/index.html: every capture's
thumbnail placed at its GPS lat/lon, linking to its report (with the interactive
before/after viewer inside). Useful to regenerate the cover after adding
captures, without re-running any restoration.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from plumb import report  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    out = report.build_index(sys.argv[1])
    sys.exit(0 if out else 1)
