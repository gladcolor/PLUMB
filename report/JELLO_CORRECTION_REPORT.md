# Correcting Rolling‑Shutter "Jello" Distortion in Parrot Sequoia RGB Imagery

**A physics‑grounded, multispectral‑referenced restoration pipeline for the Jigjiga (Ethiopia) larval‑source‑management drone surveys**

*Technical report, Emory EC‑ENV Next‑Gen LSM Ethiopia project*
*Camera: Parrot Sequoia (serial PI040378AF8H000020) on a Parrot Bluegrass quadcopter*
*Dataset: `cluster13_raw data`, 10 flights, 1,591 five‑band captures*

---

## Contents

1. [Executive summary](#1-executive-summary)
2. [Background and the problem](#2-background-and-the-problem)
3. [The physical mechanism](#3-the-physical-mechanism)
4. [Why the obvious fixes do not work](#4-why-the-obvious-fixes-do-not-work)
5. [The key idea: the mono bands are a clean ruler](#5-the-key-idea-the-mono-bands-are-a-clean-ruler)
6. [The algorithm, step by step](#6-the-algorithm-step-by-step)
7. [The measured distortion signal](#7-the-measured-distortion-signal)
8. [Results](#8-results)
9. [Batch processing at scale (multi‑process)](#9-batch-processing-at-scale-multi-process)
10. [Limitations and future work](#10-limitations-and-future-work)
11. [Reproducibility](#11-reproducibility)
12. [References](#12-references)

---

## 1. Executive summary

The RGB camera inside the Parrot Sequoia produces images in which straight edges (rooftops, walls, fences, road barriers) appear as regular wavy ripples. This is a **rolling‑shutter** artefact: the RGB sensor reads its rows one at a time over ~164 ms, and during that time the camera is shaken by propeller/airframe vibration at roughly 180–240 Hz. Each row is therefore photographed from a slightly different camera angle, and the whole row slides sideways. Stacking thousands of such rows produces the "jello" waveform.

The four **monochrome multispectral bands** (green, red, red‑edge, near‑infrared) on the *same* camera use a **global shutter** (every pixel is exposed at once), so they are geometrically clean. They are lower resolution and see through a fisheye lens, but after we warp them into the RGB camera's geometry they become a **straight‑edge ruler** against which the RGB wobble can be measured row by row and removed.

The delivered pipeline:

* diagnoses the distortion from first principles and confirms the vibration band directly from the camera's own embedded gyroscope (peak at **178 Hz**, Figure 3);
* measures the per‑row horizontal shift to sub‑pixel accuracy using **edge chains** pooled across all four bands, with a **neighbouring‑frame patch** for the fisheye corners the bands cannot resolve;
* applies only robust aggregation and *safety* conditioning (a 6 px despike inside the per‑row aggregation, gentle smoothing, a coverage taper, a tear‑proof slope cap) and **no global parametric fit**, a design choice justified by a controlled experiment (Section 4);
* preserves the EXIF/GPS/XMP metadata (zeroing only the XMP lens‑distortion coefficients, since the delivered pixels are already undistorted) so the restored JPGs remain drop‑in replacements for photogrammetry (Pix4D/OpenDroneMap);
* runs as a **resumable multi‑process batch** over all 1,591 captures.

Figure 9 shows the outcome on a wide sample of rooftops, metal roofs, walls and tarpaulins: the ripples are removed and straight edges are recovered, without introducing new artefacts on vegetation or in flat areas.

![Symptom: wavy rooftops and barriers in raw Sequoia RGB](figures/fig00_symptom.jpg)
***Figure 0.** The symptom. Three raw RGB crops (largest‑wobble tiles auto‑selected from flight `1782034800818`). Rooflines and wall edges that are physically straight appear as periodic ripples. Viewer orientation (the JPGs carry an EXIF 180° rotation flag).*

---

## 2. Background and the problem

The Sequoia is a five‑camera unit: one **RGB** camera (4608 × 3456 px, ~16 MP, a rolling‑shutter CMOS) and four **monochrome** cameras (1280 × 960 px, global‑shutter) behind narrow‑band filters: GRE (550 nm), RED (660 nm), REG/red‑edge (735 nm), NIR (790 nm). All five fire on one trigger and share one capture number, e.g. `IMG_260621_094142_0007_{RGB,GRE,RED,REG,NIR}`.

For the larval‑source‑management (LSM) surveys around Jigjiga, the drone flew low‑altitude mapping grids with high overlap. The RGB frames are the visually useful product, but a large fraction show the wavy distortion of Figure 0, which:

* breaks straight man‑made features (a problem for interpretation and for anyone tracing structures by hand), and
* injects geometric error into any downstream orthomosaic or 3‑D reconstruction, because photogrammetry assumes each image is an instantaneous perspective projection.

The goal of this work was to (a) determine the mechanism rigorously, (b) survey how others handle it, and (c) build and validate a restoration algorithm by **visual inspection on many samples**, not by trusting numerical scores. Vision was treated as the ground truth throughout.

---

## 3. The physical mechanism

### 3.1 Rolling shutter: rows are photographed at different times

A rolling‑shutter sensor does not expose the whole frame at once. It reads row after row with a fixed inter‑row delay. The Sequoia RGB stores this delay in its XMP metadata as `Camera:LineReadoutTime = 47500 ns`, i.e.

$$\tau_\ell = 47.5\ \mu\text{s per row.}$$

With $H = 3456$ rows, the time to read a whole frame is

$$T_{\text{readout}} = H\,\tau_\ell = 3456 \times 47.5\,\mu\text{s} = 164.2\ \text{ms.}$$

So the row at image coordinate $r$ (0 = top) is captured at time

$$t(r) = t_0 + r\,\tau_\ell .$$

164 ms is a long time for a vibrating airframe: at 200 Hz the camera completes **~33 full vibration cycles** during a single frame readout.

### 3.2 Vibration turns time into horizontal shift

Let the camera undergo a small angular vibration. For a pinhole camera of focal length $F$, a small rotation about the vertical (image‑$y$) axis, a *yaw* wobble $\theta(t)$, shifts the projected image horizontally by approximately

$$\Delta x \approx F\,\theta(t)\qquad(\text{small angles, near the optical axis}).$$

Because each row is exposed at its own time $t(r)$, the horizontal shift is a **function of the row**:

$$\boxed{\,dx(r) \approx F\,\theta\big(t(r)\big)\,}$$

If the vibration is a tone $\theta(t) = A\sin(2\pi f t + \varphi)$, substituting $t(r)=t_0+r\tau_\ell$ gives a spatial ripple in the image:

$$dx(r) = F A \,\sin\!\Big(\underbrace{2\pi f\tau_\ell}_{\text{rad per row}}\;r + \varphi'\Big)
       = F A \,\sin\!\Big(\tfrac{2\pi}{P}\,r + \varphi'\Big),$$

with a spatial **period, in rows**, of

$$\boxed{\,P = \dfrac{1}{f\,\tau_\ell}\,.}$$

This single relation is the heart of the diagnosis (Figure 1).

![Mechanism: rolling shutter times each row while the camera vibrates](figures/fig01_mechanism.png)
***Figure 1.** (a) The camera's yaw angle oscillates (red) while the sensor sweeps down the rows (dashed) over the 164 ms readout. (b) The resulting per‑row horizontal shift $dx(r)=F\theta(t(r))$ is a tight ripple: the "jello." Modelled here at $f=205$ Hz, amplitude 0.23°, giving ~28 px peak‑to‑peak and a ~103‑row period.*

### 3.3 The period relation matches the images and the gyro

Two independent checks confirm the model.

**(i) Measured ripple period.** The observed wobble in the RGB images has a period of about **91–135 rows** (measured directly from edge chains, Section 7). Inverting $P = 1/(f\tau_\ell)$:

| Vibration $f$ | Predicted period $P=1/(f\tau_\ell)$ |
|---:|---:|
| 177 Hz | 119 rows |
| 205 Hz | 103 rows |
| 240 Hz | 88 rows |

The predicted 88–119 rows overlaps the observed 91–135 rows (Figure 2). The amplitude also checks out: a 20–30 px peak‑to‑peak shift at $F=3594.8$ px implies a vibration amplitude of only $A = \tfrac{\text{p2p}}{2F} \approx 0.16^\circ\text{–}0.24^\circ$, a sub‑degree tremor, exactly what a well‑balanced airframe produces.

![Wobble period versus vibration frequency](figures/fig02_period.png)
***Figure 2.** The hyperbola $P=1/(f\tau_\ell)$. The measured wobble period (blue band, 91–135 rows) and the vibration band seen by the gyro (green band, 177–240 Hz) are consistent: they intersect on the curve.*

**(ii) The camera's own gyroscope.** The Sequoia embeds a burst of inertial samples in each RGB frame's XMP (`Camera:IMUAngularVelocity`): 185 records of 24 bytes, little‑endian `<Q3fI>` = (timestamp µs, $\omega_x,\omega_y,\omega_z$ rad/s, flag), sampled at 1000 Hz over ~185 ms, i.e. spanning the whole readout. Decoding this (a small novelty; the format is undocumented) and taking its power spectrum shows a **clear peak at 178 Hz** with a shoulder near 205 Hz (Figure 3), directly inside the band predicted from the image ripple.

![Embedded gyro confirms the vibration band](figures/fig03_gyro.png)
***Figure 3.** (a) The embedded gyro's three angular‑velocity axes over one frame. (b) Its power spectrum: a dominant peak at 178 Hz, inside the 177–240 Hz band. This confirms the vibration exists at the predicted frequency, but see Section 4: the gyro is **not phase‑locked** to the exposure and cannot be integrated into a correction directly.*

---

## 4. Why the obvious fixes do not work

Three natural ideas were tried and rejected **on evidence**. Documenting the dead ends is part of the result.

**(a) Integrate the gyro and undo the rotation.** This is the textbook approach for rolling‑shutter video. It fails here because the gyro timestamps and the RGB exposure clock are **not phase‑synchronised**. Welch coherence between the integrated gyro angle and the measured per‑row shift was only **0.02–0.28** in the vibration band (two test captures of the earlier cluster16 flight `1781960332355`), and a separate null‑pairing test (fitting one capture's wobble with *another* capture's gyro) matched the true pairing (R² 0.19–0.47 true vs up to 0.44 null): the amplitude and frequency are right, but the phase drifts, so subtracting the integrated gyro would sometimes *double* the wobble instead of cancelling it. The gyro is therefore used only as an **amplitude/frequency prior**, never as the correction itself.

**(b) Fit a clean sinusoid (or a few DOF per row) and resample.** A global parametric model looks attractive because the mechanism is a sinusoid. But a controlled **"ceiling test"** (warping the raw RGB directly with the *raw* per‑row edge measurements, with no fitting at all) recovered near‑perfect straight roofs. Any parametric fit, Wiener filter, band‑pass or envelope model applied on top then made things *worse*, destroying **half to four‑fifths of the correction amplitude** (the quantified ceiling test leaves 47–80% of the measured signal uncorrected across the rejected model families), because the real wobble is not a single stationary tone (frequency and amplitude wander within the frame). Conclusion: **measure and apply directly; do not fit.** Everything downstream of the measurement is limited to conservative *safety* conditioning.

**(c) Use a single band, or an existing orthomosaic, as the reference.** A single mono band does not cover the whole RGB frame, and NIR in particular is the least reliable to match to RGB directly (the spectral gap weakens SIFT correspondences; when the direct match fails, the band is anchor‑chained through RED, Section 5.2). An external DSM/orthomosaic reference injects its own errors at building edges and trees. The working solution pools **all four bands** and, for the corners, a **neighbouring RGB frame** (Sections 5–6).

---

## 5. The key idea: the mono bands are a clean ruler

Because the four mono cameras use a **global shutter**, they record every scene point at one instant, with no rolling‑shutter wobble. If we warp a mono band into the RGB camera's viewpoint, straight edges stay straight. The difference between where an edge *is* in the wavy RGB and where it *should be* in the warped mono band is exactly the per‑row shift $dx(r)$ we want to remove.

Figure 4 makes this concrete: the same corrugated roof is wavy in RGB and dead‑straight in the warped RED band.

![RGB rolling shutter versus mono global shutter](figures/fig04_rgb_vs_mono.jpg)
***Figure 4.** Left: the RGB crop, where the metal roof ridges ripple (rolling shutter). Right: the RED mono band, warped into the same geometry, where the identical ridges are straight (global shutter). The mono band is the ruler.*

### 5.1 Warping a fisheye mono band into RGB geometry

The mono lenses are near‑fisheye, so the warp is not a simple homography. For each RGB pixel we form normalised pinhole coordinates about the RGB principal point $(c_x^{\text{RGB}},c_y^{\text{RGB}})$ and focal length $F$:

$$x=\frac{u-c_x^{\text{RGB}}}{F},\quad y=\frac{v-c_y^{\text{RGB}}}{F},\quad \rho=\sqrt{x^2+y^2},\quad \theta=\arctan\rho .$$

The mono lens maps incidence angle $\theta$ to a radial distance with an odd polynomial:

$$r_f(\theta) = f_r\big(\theta + a_3\theta^3 + a_5\theta^5\big),$$

and the mono‑image sampling coordinates are

$$\text{map}_x = c_x - \frac{r_f(\theta)}{\rho}\,x,\qquad
  \text{map}_y = c_y - \frac{r_f(\theta)}{\rho}\,y .$$

The **minus signs** encode the 180° orientation flip between the RGB and mono cameras. The constants were taken from the campaign's own Pix4D self‑calibration of the RED band (principal point and polynomial directly; the tangent‑plane focal $f_r$ via a conversion factor tuned on the imagery); no manufacturer calibration report was needed: $f_r = 952.2,\ c_x = 657.97,\ c_y = 470.90,\ a_3 = 0.008435,\ a_5 = -0.144486$. The value $f_r = c/1.64$ relates the Pix4D perspective focal length $c$ to the effective tangent‑plane focal length.

Each warped band is then refined onto the RGB by a residual **SIFT homography** (Lowe 2004): 14,000 features, ratio test 0.82, RANSAC at 4 px. Inlier counts vary widely with scene texture: from the 25-inlier acceptance floor to over 1,000, with a campaign median near 150 (REG/NIR and weakly textured captures typically sit at 25–150).

### 5.2 NIR anchor‑chaining

Direct NIR → RGB matching is the least reliable of the four bands (the 790 nm band is spectrally farthest from the visible channels) and fails on a minority of captures. Whenever a band's direct match fails (most often NIR), we **anchor‑chain** it: match the band → RED *mono‑to‑mono* (same modality, easy), then inherit RED's already‑solved RED → RGB homography. This fallback recovers coverage that would otherwise be lost.

### 5.3 The resolution ellipse: why corners are hard

The mono bands are lower resolution and fisheye, so their *usable* sharpness falls off toward the frame corners. The number of mono pixels seen per RGB pixel is the local scale of the warp,

$$\text{res}(\theta) = \frac{f_r\big(1 + 3a_3\theta^2 + 5a_5\theta^4\big)\cos^2\theta}{F},$$

which drops from **0.265 at the centre to 0.140 at the corner** (Figure 5). This is the radial-direction density, the fisheye's most-compressed direction; along the horizontal measurement direction the corner density is ~0.17. The corner is thus ~2× coarser than the centre and 6–7× coarser than the RGB's own pixels. All four bands share the same ellipse, so no band can sharply measure the extreme corners; only a **neighbouring RGB frame**, whose centre falls on our corner, can (Section 6, Stage 3b).

![Mono resolution falls off radially](figures/fig05_coverage.png)
***Figure 5.** Local mono resolution across the RGB frame (mono‑px per RGB‑px). Green centre (sharp) to red corners (coarse). Because every band shares this fall‑off, the corners are the last, hardest part of the frame to correct.*

---

## 6. The algorithm, step by step

The full pipeline is shown in Figure 7 and implemented in [`rs_correct/chain_correct_core.py`](../rs_correct/chain_correct_core.py). Each stage is elaborated below with the maths and the reason it exists.

![The chain-median correction pipeline](figures/fig07_pipeline.png)
***Figure 7.** The per‑capture pipeline. Green boxes are geometry/measurement, blue are loading/aggregation/resampling, yellow is masking, red is the safety layer, purple is the metadata‑preserving output. The reference geometry always comes from the global‑shutter mono bands.*

### Stage 0: Load raw and undistort

The RGB JPGs carry an EXIF **Orientation = 3** (180°) flag. OpenCV's default `imread` silently applies it, which would flip the geometry mid‑pipeline. **Every** load therefore uses `IMREAD_IGNORE_ORIENTATION | IMREAD_COLOR`, and we work in true sensor orientation throughout (flipping only for human viewing). Getting this wrong caused two early mis‑diagnoses of "which corner is uncorrected"; it is now audited.

The RGB is then undistorted by inverting the Brown–Conrady distortion model (OpenCV convention; the polynomial maps *undistorted* to *distorted* normalised coordinates),

$$x_d = x\big(1 + k_1\rho^2 + k_2\rho^4 + k_3\rho^6\big) + 2p_1xy + p_2\big(\rho^2 + 2x^2\big),$$

using $[k_1,k_2,p_1,p_2,k_3] = [0.1876,\,-0.4981,\,-4.93{\times}10^{-4},\,-6.14{\times}10^{-5},\,0.4119]$ and $F=3594.8$, principal point $(2285.1,\,1712.9)$.

### Stage 1: Warp the four mono bands (the ruler)

As in Section 5: fisheye→pinhole analytic warp, per‑band SIFT homography, NIR by anchor‑chaining. Output: up to four straight‑geometry reference images aligned to the RGB.

### Stage 2: Vegetation mask

Wind moves leaves in the ~70 ms gap between the RGB and mono exposures (EXIF-timestamp offset, campaign average; the RGB timestamp is the later), so vegetation is an unreliable ruler (it genuinely moved, and that motion is not rolling shutter). We down‑weight it with the **Excess‑Green index** (Woebbecke et al. 1995):

$$\text{ExG} = 2G - R - B,$$

masking pixels where $\text{ExG} > \max(20,\ \text{60th percentile})$, then blurring the mask (31 × 31) so its influence tapers smoothly.

### Stage 3: Per‑row sub‑pixel edge chains

This is the measurement. For each strong near‑vertical edge in the straight reference band we walk **row by row**, searching a ±14 px window in the RGB row for the corresponding gradient‑magnitude peak and locating it to sub‑pixel precision by parabolic interpolation. The signed horizontal offset is one sample of $dx$ at that row:

$$dx(r) = x^{\text{edge}}_{\text{RGB}}(r) - x^{\text{edge}}_{\text{ref}}(r).$$

Only strong edges are used (gradient in the top 6%, `min_mag_pct = 94`), with a both‑sides uniqueness guard to reject ambiguous matches. Chains shorter than 40 rows are dropped, and each chain is high‑pass "detrended" (a 500‑row low‑pass is subtracted) to cancel any residual constant offset between bands, leaving only the wobble. Chains from all four bands are pooled, typically **4,000–11,000 detrended samples** across a frame, scene-texture dependent. Figure 6 shows the chains tracing the wavy wall edges.

![Per-row edge-chain samples on a rooftop](figures/fig06_edgechains.jpg)
***Figure 6.** Edge‑chain samples (yellow) tracking the near‑vertical wall edges of a building compound; 3,054 sub‑pixel samples in this crop alone. The chains visibly follow the jello ripple; that ripple, relative to the straight mono reference, is the signal.*

### Stage 3b: Neighbour‑frame ring patch (corners)

For the low‑resolution corner ring (where $\text{res} < 0.19$, i.e. radius $\gtrsim 2070$ px from the principal point), no band can measure. We register the **previous/next RGB frame** (whose centre overlaps our corner; the surveys fly with >60% forward/side overlap) by SIFT homography (0.5‑scale features, ratio 0.8, ≥ 20 inliers; typically several hundred) and add *its* edge chains, but **only inside the corner ring** and at **reduced weight (≤ 0.4)**, so the well‑measured interior always dominates. This is a modest but real improvement to the extreme corners (Figure 11).

### Stage 4: Robust per‑row and per‑zone aggregation

The wobble is not perfectly uniform across the frame width (perspective and residual fisheye vary it), so we summarise the pooled samples both globally and in **four horizontal zones** centred at columns 576, 1728, 2880, 4032 (half‑width 864 px). Per row $r$ and zone $z$:

$$\text{row}_z(r) = \operatorname{median}\big\{\,du : |du - m| < 6\text{ px},\ |x - Z_c^z| < 864\,\big\},\quad m=\operatorname{median}(du).$$

The 6 px despike rejects outliers; the median is robust to the rest. Rows with no chain evidence fall back to a coarse **block normalised‑cross‑correlation** measurement against the RED reference (accepted only where its dispersion `mad < 5 px`). Two guards protect these block‑only rows (added 2026‑07‑09 after the F6‑0077 field review): the value must satisfy `|dx| ≤ 12 px`, and it must be **corroborated** by another evidence row within ±24 rows agreeing to within 4 px; otherwise it is discarded. The reason is that a block‑only row is a *single* coarse measurement standing alone in an evidence‑free span, and the interpolation of Stage 5 will happily stretch one bad value into a fabricated full‑width oscillation: on F6‑0077, one spurious `+20.3 px` block row at image row 284, with no other evidence until row ~400, produced an applied ripple peaking at `+18.8 px` across rows 230–390, larger than the real distortion it replaced. The despike cannot catch this (it compares samples *within* a row; an isolated row has no peers), and the σ=3 smoothing cannot remove a spike that is the only evidence in its neighbourhood. The general lesson: guards must act on **evidence sparsity**, not just on match quality. A campaign-wide pre-guard vs post-guard sweep (tiles archived in `analysis/v1v2_review/`) surfaced the same failure class in other flights: on F3-0044 the pre-guard pipeline bent a straight boundary wall into an S-curve, and on F8-0191 and F5-0119 it introduced zigzag kinks near the frame margins; the guarded pipeline leaves all three straight. On the 53-capture evaluation sample the guards cost about 3 points of mean RMS reduction (47% to 45%): the price of refusing uncorroborated corrections in evidence-free spans.

### Stage 5: Safety‑only conditioning (no fitting)

Per the ceiling test (Section 4b), we deliberately **do not** fit or filter the signal in a way that could remove real amplitude. We only:

* (spikes were already despiked at 6 px during the Stage 4 row aggregation; no further despike is applied here);
* smooth very lightly (Gaussian $\sigma = 3$ rows);
* **taper coverage**: where evidence thins, the correction fades to zero over ~40 rows, $w(r)=\text{clip}(1.2 - d(r)/40,\,0,\,1)$ (smoothed), so unmeasured regions are left untouched rather than guessed;
* **cap the slope** at 0.9 px/row: $s \leftarrow \text{cumsum}\big(\text{clip}(\Delta s,\,-0.9,\,+0.9)\big)$, which makes tearing (a discontinuous shear between adjacent rows) mathematically impossible.

### Stage 6: Single resampling

The four zone signals are blended across the frame width with triangular weights and applied in **one** remap (avoids compounding interpolation blur). For column $c$:

$$w_z(c) = \max\!\Big(0,\ 1 - \tfrac{|c - Z_c^z|}{1152}\Big),\qquad
  dx(r,c) = \frac{\sum_z w_z(c)\,\text{sig}_z(r)}{\sum_z w_z(c)},$$

$$I_{\text{corr}}(r,c) = I_{\text{und}}\big(r,\ c + dx(r,c)\big)\quad(\text{bicubic}).$$

The correction is **horizontal only** (the dominant component); the smaller vertical component is discussed in Section 10.

### Stage 7: Metadata preservation

Photogrammetry needs the GPS tag, camera model and timing. The corrected pixels are written into a JPEG whose **APP segments (EXIF, GPS, XMP) are spliced** from the source ([`rs_correct/jpeg_meta.py`](../rs_correct/jpeg_meta.py)). One tag is amended after the splice: because the delivered pixels are in lens‑undistorted geometry (Stage 0), the XMP `Camera:PerspectiveDistortion` coefficients are zeroed in place, so downstream software does not re‑apply a lens model the pixels no longer have. The spliced tags were spot‑verified by reading them back during development (the batch pipeline itself checks only that the output file was written). With that amendment the restored file is a drop‑in replacement for the original.

---

## 7. The measured distortion signal

Figure 8 is the actual output of Stage 3–5 for capture 0007: the grey cloud is the raw per‑row chain medians; the coloured curves are the four conditioned zone signals. The peak‑to‑peak shift is **≈ 23 px**, the ripple period matches the model, and the four zones agree closely, confirming the wobble is largely (but not perfectly) uniform across the width. The flat top region is the coverage taper safely holding the correction at zero where the frame had no edge evidence.

![Measured per-row correction signal](figures/fig08_signal.png)
***Figure 8.** The measured jello waveform for one capture. Grey = raw robust per‑row medians; coloured = the four conditioned zone signals actually applied. Peak‑to‑peak ≈ 23 px, consistent with the sub‑degree vibration of Section 3.*

---

## 8. Results

Figure 9 is the primary evidence: twelve **before/after** pairs, each auto‑selected as the tile where the correction was largest (so every pair genuinely shows wobble being removed), drawn from flight `1782034800818` and restricted to built structures. Corrugated metal roofs, plastered walls, painted parapets and tarpaulins are all straightened; vegetation and flat ground are left unchanged (no false correction, no new artefacts).

![Intensive before/after results](figures/fig09_results_montage.jpg)
***Figure 9.** Twelve representative before/after pairs (ORIGINAL | RESTORED, production outputs), viewer orientation, auto‑selected by correction severity from the development flight. Capture 0015 (building compound walls) and 0043 (canopy and striped fabric) show the largest gains; the rest (0130, 0122, 0092, 0093, 0135, 0083, 0123, 0131, 0046, 0140) are corrugated and painted metal roofs and tarpaulins. Every straight man‑made edge is recovered.*

The corner case, the hardest region, where only a neighbouring frame can help, is shown in Figure 11. The maroon stripe and the roof's edge improve moderately after the neighbour‑ring patch, with substantial honest residual waviness at the very corner: the fundamental resolution limit of Figure 5, compounded by the conservative corner evidence gates of Stage 4.

![Corner restoration with the neighbour-ring patch](figures/fig11_corner.jpg)
***Figure 11.** A frame‑corner maroon‑striped roof: original (left) vs restored (right; production output). The stripe improves moderately; substantial residual remains at the extreme corner, consistent with the 6–7× resolution deficit there and the conservative corner evidence gates of Stage 4.*

**Qualitative scorecard** (from visual review of the auto‑selected samples):

| Feature type | Behaviour after restoration |
|---|---|
| Corrugated metal roofs | Ripples removed; ridges straight |
| Plastered / painted walls, parapets | Straightened |
| Painted stripes, tarpaulins | Straightened |
| Frame corners (extreme ring) | Improved via neighbour patch; small residual |
| Vegetation | Correctly **unchanged** (masked) |
| Flat ground / low texture | Correctly **unchanged** (coverage taper) |

---

## 9. Batch processing at scale (multi‑process)

The full job is 1,591 five‑band captures across 10 flights. Each capture is CPU‑heavy (four‑band SIFT on 14 k features, neighbour registration, thousands of edge‑chain samples (typically 4,000–11,000 per frame), a full‑frame remap). The launcher [`rs_correct/batch_chain.py`](../rs_correct/batch_chain.py) runs the per‑capture core as **independent worker subprocesses**, is **resumable** (skips any capture whose output already exists), and appends a JSONL progress log.

Because the pipeline mixes CPU‑bound bursts (SIFT) with serial/I‑O phases (image loads), the optimal configuration is **more independent workers, each with a small OpenCV thread cap**, not a few workers each spawning many threads. On a 28‑core host we measured (Figure 10):

| Configuration | Total threads | CPU | Throughput |
|---|---:|---:|---:|
| 4 workers, default OpenCV threads | ~112 (oversubscribed) | n/a | 3.70 frames/min |
| **8 workers × 3 threads** (production) | **24** | **69%** | **3.78 frames/min** |
| 12 workers × 2 threads | 24 | 83% | 3.03 frames/min |
| 16 workers × 2 threads | 32 (oversubscribed) | 100% | 2.22 frames/min |

The lesson: **oversubscription is the enemy.** 16 × 2 = 32 threads on 28 cores drove CPU to 100% but *tripled* per‑frame time (108 s → 342 s) through context‑switch and cache thrashing. Notably, 8 × 3 beat 12 × 2 even though both use 24 threads and 12 × 2 ran the CPU harder (83% vs 69%): giving each worker three OpenCV threads speeds up the multithreaded SIFT bursts, and eight frames in flight already keep the cores busy during those bursts while other workers' serial phases fill the gaps; a twelfth and thirteenth process just add scheduling overhead. The production run therefore uses **8 workers × 3 OpenCV threads**, detached so it survives the session, writing to `cluster13_chain_restored/<flight>/<original name>`. The completed production run processed all 1,591 captures in about 6.1 hours of wall‑clock compute, a sustained 4.37 captures/min from output‑file timestamps, slightly outperforming the 3.78 frames/min configuration‑study snapshot above, and remained resumable across interruptions (e.g. if the host sleeps).

![Multi-process batch tuning](figures/fig10_throughput.png)
***Figure 10.** Throughput vs worker/thread configuration on the 28‑core host. More independent workers with a per‑worker thread cap beat few workers with many threads; oversubscription (16 × 2) is counter‑productive.*

---

## 10. Limitations and future work

* **Horizontal only.** The correction resamples in $x$. There is a vertical wobble component (from pitch/roll vibration) of energy comparable to the horizontal (block‑NCC measures 3.3–7.3 px RMS on six sampled captures, an upper bound that includes measurement noise and residual parallax) but of far lower visibility, since a vertical shift moves a near‑vertical edge along itself; it is currently left uncorrected. It could be measured with *horizontal* edge chains and applied as a $dy(r)$ map.
* **Rows beyond the last measurement** keep their original geometry (by design; we never invent correction).
* **Extreme corners** are only partially recoverable from a single neighbour; bootstrapping from *already‑restored* neighbours would help.
* **Motion blur** (the exposure itself smears during vibration) is a separate degradation and is not addressed; it would require deconvolution and is deferred.
* **Accuracy certification.** A quantitative check against a Pix4D orthomosaic (residual straightness of known‑straight features) would turn the visual scorecard into a number.

---

## 11. Reproducibility

**Single capture**

```bash
python rs_correct/chain_correct_core.py <flight_folder> <capture_number> <prefix> [out.jpg]
```

**Full batch (multi‑process, resumable)**

```bash
python rs_correct/batch_chain.py --jobs 8 --cv-threads 3   # best on a 28-core host
# outputs -> jello_restore/cluster13_chain_restored/<flight>/<original RGB name>
# progress -> jello_restore/cluster13_chain_restored/batch_log.jsonl
```

**Key modules**

| File | Role |
|---|---|
| `rs_correct/chain_correct_core.py` | The full per‑capture pipeline (Stages 0–7) |
| `rs_correct/edge_measure.py` | Sub‑pixel edge chains, detrending |
| `rs_correct/measure_wobble.py` | Block‑NCC fallback, camera constants |
| `rs_correct/neighbor_measure.py` | Neighbour‑overlap block matching (earlier joint pipeline; the chain pipeline registers neighbour frames inline in `chain_correct_core.py`, Stage 3b) |
| `rs_correct/sequoia_meta.py` | XMP/EXIF + embedded‑gyro decode |
| `rs_correct/jpeg_meta.py` | EXIF/GPS/XMP‑preserving JPEG writer |
| `rs_correct/dataset_index.py` | Pairs the five bands by capture number |
| `rs_correct/batch_chain.py` | Multi‑process batch launcher |

**Camera constants (this Sequoia, serial PI040378AF8H000020):** $\tau_\ell = 47.5\,\mu$s/row; RGB $F=3594.8$ px, PP $(2285.1,1712.9)$, distortion $[0.1876,-0.4981,-4.93\times10^{-4},-6.14\times10^{-5},0.4119]$; fisheye warp $f_r=952.2$, $(c_x,c_y)=(657.97,470.90)$, $a_3=0.008435$, $a_5=-0.144486$.

---

## 12. References

1. Lowe, D. G. (2004). *Distinctive Image Features from Scale‑Invariant Keypoints.* International Journal of Computer Vision, 60(2), 91–110. SIFT, used for all cross‑band and cross‑frame registration.
2. Brown, D. C. (1966). *Decentering Distortion of Lenses.* Photogrammetric Engineering, 32(3), 444–462. The radial/tangential (Brown–Conrady) model used for RGB undistortion.
3. Kannala, J., & Brandt, S. S. (2006). *A Generic Camera Model and Calibration Method for Conventional, Wide‑Angle, and Fish‑Eye Lenses.* IEEE TPAMI, 28(8), 1335–1340. Basis for the odd‑polynomial fisheye warp of the mono bands.
4. Meingast, M., Geyer, C., & Sastry, S. (2005). *Geometric Models of Rolling‑Shutter Cameras.* Proc. OMNIVIS. Formalises the row‑time projection model of Section 3.
5. Liang, C.‑K., Chang, L.‑W., & Chen, H. H. (2008). *Analysis and Compensation of Rolling Shutter Effect.* IEEE Transactions on Image Processing, 17(8), 1323–1330.
6. Forssén, P.‑E., & Ringaby, E. (2010). *Rectifying Rolling Shutter Video from Hand‑Held Devices.* IEEE CVPR. Gyro/feature‑based rolling‑shutter rectification; the phase‑sync requirement that our gyro fails (Section 4a).
7. Baker, S., Bennett, E., Kang, S. B., & Szeliski, R. (2010). *Removing Rolling Shutter Wobble.* IEEE CVPR. The "wobble" terminology and image‑based (calibration‑free) rectification philosophy.
8. Grundmann, M., Kwatra, V., Castro, D., & Essa, I. (2012). *Calibration‑Free Rolling Shutter Removal.* IEEE ICCP. Supports the "measure directly, don't over‑model" stance of Section 4b.
9. Woebbecke, D. M., Meyer, G. E., Von Bargen, K., & Mortensen, D. A. (1995). *Color Indices for Weed Identification Under Various Soil, Residue, and Lighting Conditions.* Transactions of the ASAE, 38(1), 259–269. The Excess‑Green index used for the vegetation mask.
10. Parrot / Pix4D. *Parrot Sequoia camera model and metadata* (`pix4d.com/camera/1.0` XMP namespace: `LineReadoutTime`, `IMUAngularVelocity`, perspective lens model). Source of the timing and IMU fields decoded in Sections 3 and 5.

---

*Companion documents: the detailed research log is in [`analysis/FINDINGS.md`](../analysis/FINDINGS.md); the per‑band overlap study is in [`multispectral_overlay_sample_v2/MULTISPECTRAL_OVERLAY_REPORT.md`](../multispectral_overlay_sample_v2/MULTISPECTRAL_OVERLAY_REPORT.md).*
