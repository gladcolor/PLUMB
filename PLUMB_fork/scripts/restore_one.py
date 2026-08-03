"""Restore a single Sequoia capture.

    python scripts/restore_one.py <flight_dir> <capture_num> <out.JPG> [report_dir]

If a report_dir is given (or --report is set via the batch runner), a
self-contained QC report (report.html + figures + JSON + CSV) of the correction
is written there.

Example (from the repository root, using the bundled sample data):

    python scripts/restore_one.py sample_data/1782135118491_remote 77 restored_0077.JPG
    python scripts/restore_one.py sample_data/1782135118491_remote 77 restored_0077.JPG report_0077/
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

if os.environ.get("CV_THREADS"):        # honoured by scripts/restore_batch.py --cv-threads
    import cv2
    cv2.setNumThreads(int(os.environ["CV_THREADS"]))

from plumb import restore_capture  # noqa: E402

if __name__ == "__main__":
    if len(sys.argv) not in (4, 5):
        print(__doc__)
        sys.exit(1)
    report_dir = sys.argv[4] if len(sys.argv) == 5 else None
    restore_capture(sys.argv[1], int(sys.argv[2]), out_jpg=sys.argv[3],
                    report_dir=report_dir)
