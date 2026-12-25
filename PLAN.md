# Scoring sensitivity follow-up

## 2026-10-24: Letter bias and the quantization comparison

The existing pooled result is known. These are exploratory follow-ups on saved scores, not independent model replications. Freeze these rules before computing the new endpoints. No new inference or GPU is needed.

### CPU: hard decisions versus soft score averaging
Hypothesis: much of cyclic accuracy depends on information below the winning letter, rather than consistent answers across rotations. Use all 4,972 saved paired items, with a separate test-only report. Compare original-order argmax, mean accuracy across four individually scored rotations, hard plurality over mapped answer identities (split ties fractionally across tied answers), and the existing mean-logprob argmax. Report same-letter-across-rotations frequency and soft accuracy within that subset. A soft-minus-hard 95% paired interval wholly above zero supports the hypothesis. If it crosses zero, do not claim soft scores explain the gain. If Q4 changes sign between endpoints, lead with scorer sensitivity rather than universal degradation.

### CPU: calibration without a four-pass ensemble
Hypothesis: a fixed additive letter offset can reverse the apparent Q4 advantage even with one evaluation per test question. Independently for each format, estimate the mean original-order letter logprobs on the 2,203 train items, without using gold labels. Subtract these four offsets from original-order test logprobs and take argmax, ties first letter. Evaluate only the 2,203 test items; validation is unused. Compare calibrated and original accuracy and Q4 minus BF16. Negative upper CI for the calibrated Q4 difference supports a direction change without ensembling; a CI crossing zero leaves this explanation unresolved. Compare with cyclic test-only results using the same items. Fixed calibration is a diagnostic, not a tuned deployment method.

For both: paired question bootstrap, 20,000 draws, seed 20261024, two-sided percentile 95% intervals. For fractional outcomes bootstrap multinomial counts of distinct differences, equivalent to item resampling. Intervals condition on the fitted calibration and do not include calibration-set uncertainty. No multiple-testing claims; all comparisons descriptive. Save per-item outputs, source hashes, summaries and figures. Verify alignment and reconstruct the saved cyclic endpoint.

Sample size is fixed by available scores, not significance. At paired discordance 0.09, approximate 95% half-width is 0.83 pp pooled and 1.25 pp on test; about 7,066 items would be needed for 80% power to distinguish a one-point difference from zero. Small differences can remain unresolved. Subgroup estimates are less precise.

Budget: each CPU analysis under five minutes, under 500 MB expected, two threads maximum. Pilot on 32 records for timing and integrity, then full saved sample. Use the shared CPU wrapper for the full analysis. No GPU work is required for the narrower measurement claim; generalizing across models or quantization recipes remains outside scope.

## 2026-10-25: Recipe-free 4-bit check and calibration-uncertainty check (Qwen3-0.6B, ARC-Easy)

Two follow-ups. Both exploratory; the registered pooled result above is unchanged. Rules below are frozen before any accuracy is computed from the new runs.

### Gap being closed
(1) The Q4 loss was measured only with prebuilt imatrix GGUF files, so bit width is confounded with a quantization recipe. (2) The earlier calibration interval conditions on offsets fitted once on the train split, and the calibrated comparison only covers 2,203 test items.

### Experiment A (CPU, folder `plain-rtn-check/`): plain round-to-nearest weights, no imatrix
- Model: Qwen/Qwen3-0.6B from the local Hugging Face cache, run in torch on CPU in fp32 as the full-precision reference. Variants: the reference, plus plain symmetric round-to-nearest 4-bit weights (block size 32, one fp scale per block, applied to every linear layer in the transformer blocks; embeddings and output head kept in fp32), and 3-bit with the same layout if time allows. Weights are quantized then dequantized ("fake quantization"), so this measures rounding error only, not file size or speed.
- Items: the first n items with split == test in `quant-ladder-logprob/results/items.json` (file order, no label use). n is set by a timing pilot on 3 items (timing only, no accuracy read), between 400 and 1,000, and recorded in the folder README before scoring.
- Prompt and scoring: identical to the earlier study (same chat-format prompt, next-token log probability of A/B/C/D, four cyclic rotations, mapped back to answer text).
- Endpoints, all paired question-level bootstrap, 20,000 draws, seed 20261025, 95% percentile intervals, variant minus reference:
  1. Primary: four-rotation mean-logprob accuracy.
  2. Label-free single-order correction: original-order scores minus the mean original-order letter log probabilities of that variant over the same items (no gold labels used).
  3. Original-order argmax (the uncorrected scorer).
  4. Harness check: fp32 reference versus the saved GGUF BF16 on the same items (accuracy difference and fraction of identical mean-logprob predictions).
- Decision rule for the 4-bit variant, on endpoint 1: "loss of at least 1 pp supported" if the upper bound of the interval is below -1; "no loss beyond 1 pp" if the lower bound is above -1; otherwise inconclusive. Endpoints 2 and 3 are reported with the same labels but are descriptive.
- Power: from the earlier study the Q4/BF16 paired discordance was about 0.09, giving an SE of about sqrt(0.09/n): 1.35 pp at n=500, 0.95 pp at n=1,000. This resolves a true -2 pp against the 1 pp margin only at the upper end of n. If the interval straddles -1 it stays inconclusive.
- What changes the headline: if plain RTN 4-bit shows no loss (interval within ±1 pp) the "Q4 costs about 2 points" line becomes recipe-specific. If it shows a similar or larger loss, the loss is not an imatrix artefact.
- Compute: CPU, 2 threads, <3 GB. Size from pilot; hard budget 3.5 h for the whole sweep, checkpointed per item.

### Experiment B (CPU, folder `calibration-uncertainty/`): saved scores only
- Data: the saved original-order and rotation scores for all 4,972 items and five formats (`quant-ladder-logprob/results/confirm_*.jsonl`).
- B1: bootstrap that refits the letter offsets inside every resample (offsets from resampled train items, evaluation on resampled test items), so the interval includes calibration uncertainty. 20,000 draws, seed 20261025.
- B2: cross-fitted calibration over all 4,972 items: 5 folds (stratified by split, seeded), offsets fitted on the other four folds, evaluated on the held-out fold; Q4 minus BF16 with paired item bootstrap. Also report per split.
- B3: reverse direction: offsets fitted on test+validation, evaluated on train.
- Decision: a calibrated Q4 minus BF16 interval wholly below zero supports "direction survives"; the 1 pp margin applies only as a descriptive label. Compute: seconds.

### GPU
None needed for these. A second model size or a non-imatrix llama.cpp GGUF Q4_K_M would be the GPU extension; see the post's gpu_spec if written.

Timing pilot (3 items, no accuracy read): about 1.2 s per item (four forward passes). Frozen sample size for Experiment A: all 2,203 test items, variants run in the order reference, 4-bit, 3-bit (about 45 minutes each).

### Amendment (written after the reference and symmetric 4-bit runs were scored, before the next run)
The symmetric 4-bit variant lost far more than the imatrix Q4_K_M file (see `plain-rtn-check/`). To see how much of that gap is the quantizer layout rather than bit width, one more variant is added: asymmetric (min/max, scale plus zero point) round-to-nearest 4-bit with the same block size 32, named `rtn4a`, same items, same endpoints and decision rules. This variant was added after seeing the symmetric result and is labelled as such everywhere.

## 2026-10-26 second pass

### Matched held-out calibration across rounding recipes
The existing recipe tables estimate letter offsets on the same test items they score, whereas the main scoring comparison fits offsets on train. This control asks whether the single-order recipe comparison survives estimating offsets on different questions, using identical folds for all formats.

Before scoring: use all 2,203 saved test items; shuffle their indices with NumPy default_rng seed 20261026, assign five folds by shuffled index modulo five. For each format, fit four mean letter log-probability offsets on the other four folds, with no answer labels, then predict the held-out fold. Use GGUF BF16 for GGUF Q4_K_M and Torch BF16 for asymmetric and symmetric round-to-nearest weights. Include symmetric 3-bit descriptively. Save per-item folds, raw score vectors, offsets, predictions, correctness and source hashes. No new model inference.

Primary endpoints: each of the three 4-bit formats minus its own BF16 reference under held-out single-order calibration. Paired question bootstrap, 20,000 draws, seed 20261026 in a separate generator. Report observed point differences, not bootstrap means. The direction survives if the upper 95% percentile bound is below zero. A loss beyond one percentage point is supported only if the unrounded upper bound is strictly below -1; otherwise do not assert that margin. These intervals condition on the fitted fold offsets; they do not include refit uncertainty or independent training replication. All comparisons exploratory.

Secondary diagnostic: paired difference between each RTN loss and the GGUF Q4 loss, using the same questions and each harness's reference. An interval containing zero does not establish a recipe ranking. This still cannot isolate importance matrices from mixed precision or runtime differences. Also reconstruct original-letter and mean-logprob endpoints as integrity checks. Budget: under five CPU minutes and 500 MB, two threads; run through the shared CPU wrapper.
