# Rolling-shutter "jello" correction — parameter ablation study

**Scope.** 23 hard/typical c13 captures (Jigjiga, Ethiopia LSM Sequoia RGB), one-factor-at-a-time
sweep of the nine core matcher/chain/detrend parameters, 552 full corrections scored against two
metrics with coverage tracked. Goal: find out which of the pipeline's hand-set thresholds are
load-bearing, which are already near-optimal, and where real gains are (and are **not**) available.

---

## TL;DR

1. **The correction works on hard frames.** Vs the uncorrected RAW image, the production defaults cut
   the chains-residual by **0.97 px (20/23 frames improved)** and the independent probe-vs-NIR by
   **0.12 px (16/23)**.
2. **Every default sits at or near its sensitivity optimum.** Blur σ=1.6, search ±14 px, anchor-gate
   94 %, min-chain 40 rows, detrend-cutoff 500 rows — each is at the minimum (or the knee) of its
   sensitivity curve. The pipeline is well-calibrated, not accidentally tuned.
3. **The two most-questioned components are empirically justified — by the *independent* metric.**
   Ablating vegetation masking or detrending *lowers* the self-consistency metric (chains) but *raises*
   probe-vs-NIR (veg) or chains (detrend). They earn their place.
4. **No single one-factor change robustly beats the defaults on both metrics.** The best any variant
   manages is a ~0.02–0.09 px chains gain that the independent probe declines to confirm.
5. **The coverage confound is real and pervasive.** Almost every setting that lowers the chains-residual
   does so by *admitting more samples* (looser gate, wider search, shorter chains) — and the independent
   probe is flat-to-worse. This is the same trap that produced the false sub-pixel-anchor "win" earlier,
   now visible across nine parameters at once.

**Recommendation: keep the production defaults.** The only defensible, probe-neutral tweak is nudging
the detrend cutoff 500→800 rows (a ~0.02 px effect). Meaningful further gains require *structural*
changes (contrast-polarity handling, phase-congruency cross-spectral matching), not knob-turning —
consistent with the earlier improvement-panel shortlist.

---

## Method

**Frames (23 of 24 analyzed).** Selected from all 1,591 c13 captures via a cheap RGB-only "hardness"
proxy (trace the strongest vertical edges, high-pass, jello-band RMS) so we did not have to
band-register the whole survey. We took the hardest + a median frame from each of the 10 flights plus
the globally-hardest remainder, spanning wobble 11.0–14.7 and **all 10 flights**. One frame
(1782034800818 / …_0130) failed band-registration and was dropped.

| difficulty | count | wobble proxy |
|---|---|---|
| hard (flight-hard + global-hard) | 12 | 12.9 – 14.7 |
| typical (flight-median) | 11 | 11.0 – 13.2 |

**Protocol — one-factor-at-a-time (OFAT).** Starting from the production defaults, each parameter was
swept over 3–4 values (or on/off) with everything else held fixed. For every one of the 552 resulting
settings we built the **complete** correction — 4-band edge measurement → chain-link + detrend →
per-row median → per-row image warp — and scored the corrected image with:

- **chains-residual** — `edge_samples → chain_detrend` on the corrected image vs the RED reference,
  reported as row-median RMS. Graded with a **fixed** (production-default) evaluator so the score is
  never the setting grading its own homework.
- **probe-vs-NIR** — an *independent* measurement path: per-row NCC of the corrected image against the
  NIR band on coherent tiles, 250-row high-pass. This does not use edges or anchors, so it cannot be
  gamed by the matcher's own choices.
- **coverage** — samples, chains kept, rows measured.

Results are reported as the **paired Δ vs each frame's own baseline** (so frame difficulty cancels).
Negative = better. `win%` = fraction of frames where a variant improved chains-residual *and* did not
worsen probe by more than 0.02 px.

**Why track coverage.** A setting can lower the chains-residual simply by refusing to measure the hard
rows. Coverage + the independent probe expose that: a "win" that comes with a big coverage jump and a
probe regression is survivorship, not accuracy.

---

## Does the correction help at all?

Yes, clearly, on these deliberately-hard frames:

| vs RAW (paired mean Δ) | chains-residual | probe-vs-NIR |
|---|---|---|
| production correction | **−0.97 px** (20/23 improved) | **−0.12 px** (16/23 improved) |

Three frames where it did **not** help are instructive: …_0032 (probe +0.11), …_0148 (chains +0.07),
and …_0191 (chains **+1.18** — a genuine over-correction). 0191 is the wind-blown-fabric case from the
earlier fence investigation: its dominant displacement is object motion during readout, which is not
row-common jello, so the row-warp overshoots. This is a **limitation of the model**, not a parameter to
tune — and the ablation confirms it: on 0191 the only thing that helped was ablating detrend (letting
the correction do less).

---

## Per-parameter sensitivity

![OFAT sensitivity curves](ablation_figs/sensitivity_continuous.png)

*Paired Δ vs the production default (green line) for the five continuous knobs. Blue = chains-residual,
red = probe-vs-NIR; both ↓ = better.*

| factor | default | reading |
|---|---|---|
| **blur σ** | 1.6 | U-shaped; minimum ≈ 1.6–2.0. σ=2.0 is a hair better on chains (−0.03) but probe-flat. Too-sharp (0.8) or too-blurry (2.6) both worse. **Default optimal.** |
| **search ±px** | 14 | Steep penalty below 14 (±8 → +0.37 chains, −114 coverage: the window truncates real displacements). Above 14 chains improves slightly (18/24 ≈ −0.02) *but only by adding coverage* (+43/+81), and probe **worsens** (+0.04). The ±14 knee is the right compromise. |
| **anchor gate %** | 94 | Monotone: a *looser* gate (88–91) lowers chains (−0.05…−0.09) and adds coverage, but probe is flat-to-worse. Tightening (98) sharply worse (+0.15, −63 coverage). Default slightly conservative; 91 is a marginal, probe-unconfirmed option. |
| **min chain rows** | 40 | Longer chains are strictly worse (80 → +0.46, 120 → +0.59) as coverage collapses. Shorter (20) matches default chains with +246 coverage — but probe worsens (+0.04). **40 is the sweet spot.** |
| **detrend cutoff rows** | 500 | Lowering to 250 over-cuts into the jello band (+0.04). Raising to **800–1200 is marginally better** (−0.02…−0.03 chains) with **flat probe** — the one probe-neutral improvement found. |

---

## Component ablations (on/off & variants)

![Component ablation bars](ablation_figs/ablation_toggles.png)

- **sub-pixel reference anchor** (0→1): chains −0.02, probe **+0.01** (worse), win 39 %. Within noise; the
  independent probe declines to confirm. This reproduces the dedicated A/B across 23 frames — **do not
  adopt.** The pipeline's chain-detrend + multi-band pooling already suppress the integer-rounding it
  targets.
- **operator Sobel → Scharr**: chains +0.03 (worse), probe −0.003 (negligible). **A wash** — Scharr ≈
  Sobel, as predicted; the σ=1.6 pre-blur dominates the effective derivative kernel.
- **vegetation mask OFF** (veg_max→1): chains **−0.09 (better!)** but probe **+0.03 (worse)**, +19
  coverage. The masked wind-blown canopy edges *help* the self-consistency metric (more samples) but
  *hurt* the independent one — exactly why the mask exists. **Justified.**
- **detrend OFF** (mean-only): chains **+0.12 (worse)**, probe flat. Removing the 500-row high-pass leaves
  the slow cross-modal bias in the correction, and the image gets less straight. **Justified.**

---

## The cross-cutting finding: the coverage confound

Read the two figures together and one pattern dominates. **Every knob that lowers the chains-residual
does it by measuring more rows** — looser anchor gate, wider search, shorter minimum chain, no veg mask.
And in every one of those cases the *independent* probe-vs-NIR is flat or worse. The chains-residual, be­ing
built from the matcher's own accepted samples, systematically over-credits whatever admits more samples;
only the independent probe keeps it honest.

This is the same mechanism that produced the earlier false "sub-pixel anchor" win (a coverage change from
perturbed chain-linking, not an accuracy gain). Seeing it recur across nine parameters is the study's
most important methodological result: **on this pipeline, chains-residual alone is not a safe optimization
target; a coverage-controlled, independent-metric protocol is mandatory.**

---

## Recommendations

1. **Keep all production defaults.** Each is at or beside its sensitivity optimum, and no OFAT change
   improves both metrics on a majority of frames.
2. **Optional, low-risk:** detrend cutoff 500 → 800 rows (−0.02 px chains, probe-neutral). Marginal;
   adopt only if re-confirmed on a fresh frame set.
3. **Do not adopt:** sub-pixel reference anchor, Scharr, looser anchor gate, wider search, shorter chains
   — all trade a small self-consistency gain for a probe regression or a coverage confound.
4. **Where real gains live (not OFAT):** contrast-**polarity** handling (recover soil/veg edges that
   reverse sign in NIR/REG, where probe-vs-NIR is most sensitive) and **phase-congruency** cross-spectral
   matching. These change *what is measured* rather than refine sub-pixel localization, so they can move
   the independent probe. Both need their own coverage-controlled A/B.
5. **Model limitation, not a parameter:** frames dominated by object motion during readout (e.g. 0191,
   wind-blown fabric) are over-corrected by a row-common warp. A per-region coherence gate — already
   prototyped in restore-v2 — is the right fix, not a threshold change.

---

## Limitations

- The hardness proxy is RGB-only and compresses the difficulty range (9–15); it is used only for **frame
  selection**, not for any conclusion.
- chains-residual is self-referential; mitigated here by a fixed evaluator + the independent probe, but
  the coverage confound shows it must never be optimized alone.
- OFAT does not probe **interactions** (e.g. wider search × looser gate). A follow-up factorial on the 3–4
  most interesting factors would close that gap.
- 23 frames, one flight-cluster (c13). Cross-cluster (c16) confirmation is future work.

*Generated from `ofat_ablation.py` (552 corrections) and `ofat_report.py`. Interactive per-frame
exploration: the app's **Tune: ablation** tab (`/api/tune`).*
