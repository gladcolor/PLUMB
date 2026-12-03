# PLUMB — Per-Line Undistortion with Multispectral Bands

Rolling-shutter "jello" correction for Parrot Sequoia RGB imagery, using the
camera's own co-rigged **global-shutter** mono bands (RED/GRE/REG/NIR) as a
distortion-free reference captured at the same instant. Developed for the
Jigjiga (Ethiopia) larval-source-management drone campaign.

![before / after](PLUMB/docs/before_after.jpg)

*A compound wall in raw Parrot Sequoia RGB (left) and after PLUMB (right).*

The RGB sensor reads out line-by-line over ~164 ms while ~200 Hz airframe
vibration bends every straight edge into waves. PLUMB measures the per-row
displacement of the RGB frame against analytically-warped band references
(fisheye → pinhole, SIFT/LoFTR residual registration, edge-chain tracking)
and inverts it in a single resample. Campaign-scale evaluation: per-row
residual RMS 3.30 → 1.74 px (47 % reduction) over 54 captures across ten
flights, with held-out flights generalizing.

## The problem

![jello artefact in raw RGB](PLUMB/docs/symptom.jpg)

*Three crops of raw Sequoia RGB (3 m scale bar). Walls, roof sheets and fences
that are straight on the ground come out as waves.*

## The idea

![rolling-shutter RGB vs global-shutter RED band](PLUMB/docs/principle.jpg)

*The same scene at the same instant: the rolling-shutter RGB frame (left) is
wavy, the global-shutter RED band (right) is straight. That straight band is
the reference PLUMB measures against.*

![why the rows sway](PLUMB/docs/mechanism.png)

*Why waves: (a) the airframe vibrates through many cycles while the rows are
read out one after another over 164 ms; (b) each row therefore lands at a
different horizontal shift, a ripple with a period of about 103 rows in this
example; (c) the period law P = 1/(f·τℓ): the gyro-measured vibration band
(177–240 Hz) predicts the ripple periods measured in the images (91–135 rows).*

## How it works

![pipeline](PLUMB/docs/pipeline.png)

![edge-chain samples](PLUMB/docs/edge_chains.jpg)

*The measurement: sub-pixel edge-chain samples (yellow) followed row by row
along straight structures, 3,054 samples in this capture.*

## Results

![original vs restored, ten flights](PLUMB/docs/results_gallery.jpg)

*Original / restored crop pairs, one from each of the ten flights (F1–F10,
5 m scale bars). Black margins are areas with no source pixels after the
geometric correction.*

![per-capture evaluation](PLUMB/docs/quantitative.png)

*Per-row RMS displacement against the band reference for the 53-capture
evaluation sample in the manuscript: (a) every capture before and after,
grouped by flight; (b) restored vs original, where points below the dashed
line improved.*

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
