# Calibration point estimates were bootstrap means

Status: fixed in current analysis, corrected summaries and publication tables; earlier outputs preserved.

`calibration-uncertainty/analyze.py` originally returned the mean of the bootstrap distribution as its point estimate. The observed train-to-test difference is -2.7235588 pp. The fixed-offset bootstrap mean was -2.7319905; the refit bootstrap mean was -2.5636405. Both rows should display the same observed -2.72 point estimate with their respective intervals. Validation cross-fit is observed -3.5335689 pp, not the bootstrap mean -3.5493640 pp. The pooled original-letter difference is +9.5132743 pp (+9.51), rather than the rounded bootstrap mean +9.52.

The refit upper bound is -0.9986382 pp. Although it rounds to -1.00, it is greater than -1 and cannot support a loss beyond one point under the strict rule. It remains below zero, supporting the direction.

The original programs and summaries reproduced exactly before correction. `verification/calibration_original.py` preserves the original calculation for reproduction. The corrected program writes `results.recomputed.json`; `results.corrected.json` retains historical bootstrap means explicitly as diagnostics and adds observed `pp`. All intervals are unchanged. The table generator reads corrected values and writes new filenames. `table-calibration.corrected.png` is the full corrected table; the shorter publication table is in `verification/tables/`.

The archived `results.json` and `table-calibration.png` are historical and should not be used as current point-estimate tables. See `verification/number_audit_2026-10-26.md` for the complete numerical inventory.
