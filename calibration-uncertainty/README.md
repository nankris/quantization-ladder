# Calibration uncertainty check

Reuses saved original-order letter scores (no new inference) to test whether the Q4 loss under a letter-offset correction survives (B1) refitting the offsets inside every bootstrap draw, (B2) 5-fold cross-fitting over all 4,972 items, and (B3) fitting on test+validation and scoring train. Rules: `../PLAN.md` (2026-10-25). Code: `analyze.py`; output: `results.json`; `table-calibration.png`.

Q4_K_M minus BF16 after correction: -2.56 pp (-4.09, -1.00) with offsets refitted per draw (test, n=2,203); -2.84 (-3.82, -1.87) cross-fitted on all 4,972; -2.86 (-4.31, -1.36) in the reverse direction. Uncorrected original letters on the same items: +9.52 (+8.59, +10.46). Letter offsets are fitted per format without using gold labels. Descriptive; the registered pooled verdict is unchanged.

## Corrected point estimates (2026-10-26)

The original `results.json` and table are preserved historical outputs. Their `mean` fields average bootstrap draws rather than report observed differences. Use `results.corrected.json` or rerun `analyze.py` to create `results.recomputed.json`: both give observed train-to-test -2.72 pp for fixed and refitted offsets. Their intervals remain [-4.18, -1.27] and [-4.09, -1.00]. Observed validation cross-fit is -3.53 pp. The unrounded refit upper bound is -0.9986382, so a loss beyond one point is inconclusive. `table-calibration.corrected.png` replaces the historical table for current interpretation. The original calculation and the fixed program were both rerun; all confidence intervals reproduced exactly. See `../issues-found/17-calibration-estimates-and-rounded-margin.md`.
