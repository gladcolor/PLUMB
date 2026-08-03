# PLUMB — Per-Line Undistortion with Multispectral Bands

Rolling-shutter "jello" correction for Parrot Sequoia RGB imagery, using the
camera's own co-rigged **global-shutter** mono bands (RED/GRE/REG/NIR) as a
distortion-free reference captured at the same instant. Developed for the
Jigjiga (Ethiopia) larval-source-management drone campaign.

The RGB sensor reads out line-by-line over ~164 ms while ~200 Hz airframe
vibration bends every straight edge into waves. PLUMB measures the per-row
displacement of the RGB frame against analytically-warped band references
(fisheye → pinhole, SIFT/LoFTR residual registration, edge-chain tracking)
and inverts it in a single resample. Campaign-scale evaluation: per-row
residual RMS 3.30 → 1.74 px (47 % reduction) over 54 captures across ten
flights, with held-out flights generalizing.

## Repository layout

| Path | Contents |
|---|---|
| `PLUMB_fork/` | **Active pipeline** (authoritative): the `plumb` package, batch scripts, tests, notebooks. Includes the learned-edge evidence sources (TEED, MuGE) and the equal-vote **Sobel+TEED+MuGE ensemble** (`PLUMB_EDGE=teed+muge`) used for the cluster 11/12 deliveries. |
| `PLUMB/` | Stable v1 package with bundled `sample_data/` for a runnable demo (pre-ensemble). |
| `paper/` | ISPRS manuscript source (`ISPRS_manuscript.md`), figures, figure scripts. |
| `report/` | Plain-language technical report (`JELLO_CORRECTION_REPORT.md`) with figures. |
| `rs_correct/` | Original research pipeline (block matching, joint neighbor solve, chain correction) that PLUMB grew out of. |
| `changelog_tools/` | Conversation/idea-log exporters used during development. |
| `inspector_app/` | Flask QC viewer (raw vs restored, band references, live tuning endpoints). |

## Quick start

```bash
cd PLUMB_fork
pip install -r requirements.txt
python scripts/restore_one.py <flight_dir> <capture_num> restored.JPG
# batch, resumable:
python scripts/restore_batch.py --root <dir with */_remote flights> --out <out_dir> --loftr-rescue
# ensemble edge evidence (needs torch + TEED/MuGE checkouts, see plumb/learned_edges.py):
PLUMB_EDGE=teed+muge python scripts/restore_one.py ...
```

Restored JPEGs carry the source capture's full EXIF/GPS/XMP with the lens
distortion coefficients zeroed (outputs are in undistorted geometry).

## License

MIT — see `LICENSE` in `PLUMB_fork/`.
