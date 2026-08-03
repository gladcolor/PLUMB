# Case study: why the block-fallback guards exist (capture F6-0077)

This note documents the field failure that motivated the two guards in
`plumb.pipeline.block_fallback()`. It is a useful cautionary tale for anyone
modifying the evidence-aggregation stage.

## The symptom

In one delivered image, a mildly wavy compound wall came out of the pipeline
with *sharper, deeper* zigzag kinks than the original — the correction had
made a region worse.

## The forensics

The affected rows (~230–400) had **no chain evidence at all** in their part
of the frame: the scene there was a large green tarpaulin (correctly excluded
by the vegetation mask) and a wall whose chains only began at row 400.

Into that evidence-free span, the block-NCC fallback contributed exactly
**one row**: row 284, with dx = **+20.3 px**. The value passed the dispersion
gate (`mad < 5`) because that gate measures *match agreement*, not
*plausibility* — and a single row has no peers, so the per-row despike could
not catch it either.

The conditioning stage then did exactly what it is designed to do with sparse
evidence — interpolate — and stretched the one bad value into a smooth,
full-width oscillation running from **+18.8 px to −11.3 px across ~160 rows**.
Every safety mechanism was individually satisfied: the coverage taper saw
"evidence" at row 284 and kept full weight; the ±0.9 px/row slope cap was
respected (the fabricated wave was gentle); the σ=3 smoothing cannot remove a
spike that *is* the only evidence in its neighbourhood.

## The lesson

> Guards must act on **evidence sparsity**, not just on match quality.

A measurement that stands alone in an evidence-free span, feeding an
interpolator, has effectively unlimited leverage. The two guards added:

1. **Magnitude bound** — a block-only row must satisfy |dx| ≤ 12 px.
2. **Corroboration** — it must agree (within 4 px) with at least one other
   evidence row within ±24 rows; an uncorroborated block row is discarded.

On a 36-capture audit these guards changed ~78% of outputs somewhere in the
frame, always by *removing* fabricated corrections; visual review confirmed
no genuine correction was lost (the corrected regions are chain-driven, and
chains are unaffected).

Notebook [04_aggregation_and_safety](../notebooks/04_aggregation_and_safety.ipynb)
reproduces this failure on the bundled sample capture — the guarded and
unguarded signals are plotted side by side.
