# Recipe confound tested; calibration interval now includes refit uncertainty

## What
Earlier follow-ups left two gaps: bit width was confounded with the imatrix recipe of the prebuilt GGUF files, and the train-fitted calibration interval ignored uncertainty in the fitted offsets.

## Evidence
- `plain-rtn-check/summary.json` (n=2,203 test items): plain round-to-nearest 4-bit weights lose -3.22 pp (asymmetric, CI -4.63 to -1.82) and -8.94 pp (symmetric, CI -10.80 to -7.08) under four-rotation mean logprob, against -1.68 pp for the imatrix Q4_K_M file. Original-order scoring gives +7.99 (asymmetric) but -14.21 (symmetric, picks A on 99% of questions).
- `calibration-uncertainty/results.json`: calibrated Q4 loss -2.56 pp (-4.09, -1.00) with offsets refitted per bootstrap draw; -2.84 (-3.82, -1.87) cross-fitted on 4,972 items; validation split -3.55 (-6.54, -0.53), so the earlier "about zero on validation" holds only for the mean-logprob scorer.
- Harness check: the torch bf16 reference matches the saved GGUF BF16 (98.6% identical predictions, -0.45 pp).

## Impact
"Q4 costs about 2 points" is recipe-specific: 4-bit costs 1.7 to 9 pp depending on the quantizer. The direction of the loss under a letter-corrected scorer does not depend on how the offsets are fitted.

## Status
Documented. A non-imatrix llama.cpp Q4_K_M and a second model size remain untested (would need GPU, see the post's notes). Fake quantization is not a real GGUF format. The asymmetric variant was added after seeing the symmetric result (disclosed in `PLAN.md`).
