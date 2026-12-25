# Numerical verification

`number_audit_2026-10-26.md` traces all numerical tokens in the starting manuscript and its figure sources, plus the final manuscript and new tables. Its companion `number_audit_entries.json` is machine-readable; `audit_counts.json` records counting rules and totals. Model labels, repeated appearances, figure-source numbers, spelled cardinals and structural ordinals count as occurrences, not independent statistical claims.

The starting inventory contains 400 occurrences in 85 groups. Nine occurrences across six groups needed correction or removal. The final text and replacement sources add 146 checked occurrences. Statistical corrections concern calibration populations, bootstrap means reported as observed estimates, and rounding at a strict decision threshold. Interpretation changes are documented separately in `../issues-found/`.

## Reproduction

`reproduce.py` reruns the original scoring sensitivity, RTN and calibration calculations into `reproduction/`. All numerical fields matched exactly after excluding timing and memory. Elapsed script times were 1.71, 80.96 and 85.87 seconds, respectively. `calibration_original.py` preserves the original bootstrap-mean implementation; the active corrected program instead writes `../calibration-uncertainty/results.recomputed.json` and took about 81 seconds. `correct_calibration.py` independently derives observed point estimates from the archived accuracies. The audit checks that the corrected program agrees and every interval is unchanged.

`recompute_figure_data.py` reproduces all original recipe-plot endpoints and intervals without rewriting the plot. `recomputed_evidence.json` contains independently reconstructed original counts, split sizes, same-letter outcomes, GGUF recipe accuracies and pooled estimates. `build_audit.py START_MANUSCRIPT FINAL_MANUSCRIPT` produces the inventory and asserts numerical reproduction and corrected-estimate agreement.

Longer analyses ran in the shared CPU wrapper with two threads and its 3 GB process-tree cap. The new held-out control used 0.77 seconds and 107.58 MiB; see `../heldout-recipe-calibration/`. No model inference was run.

## Publication assets

`make_tables.py` creates the two replacement table sources in `tables/`, directly from audited summaries. PNGs were rendered with table2png and visually inspected, as was the complete corrected calibration table. The original scoring table remains valid. Original recipe tables and plot are archived; the publication now uses a compact table that distinguishes rotation averaging from held-out calibration. Current repeated GGUF mean-logprob and fixed train-calibration intervals consistently use the original scoring table's bootstrap RNG sequence.

The full corrected calibration table is `../calibration-uncertainty/table-calibration.corrected.png`; its source is `../plain-rtn-check/table-calibration.corrected.md`. Original raw results and earlier image assets were preserved.
