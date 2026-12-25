# Calibration populations and recipe claims were mixed

Status: corrected in the manuscript and clarified tables; model/recipe generalization remains limited.

The headline used -2.77 pp [-4.27, -1.32], computed with offsets fitted on the same 2,203 test questions. The first scoring table used separate training questions, giving -2.72 pp [-4.22, -1.27]. Both computations are real, but they are different estimators. The headline now consistently uses train-fitted offsets. Clarified historical recipe-table sources explicitly label their test-fitted calibration.

A matched held-out control now uses five identical test-item folds for all recipes. GGUF Q4_K_M loses -2.86 pp; asymmetric rounding loses -2.09 pp; symmetric rounding loses -27.78 pp, each relative to its own BF16 runtime reference. The asymmetric-minus-GGUF loss contrast is +0.77 pp [-1.13, +2.68], so it does not establish a recipe ranking under this scorer. The previous unqualified claim that the prebuilt file was clearly best has been removed.

Additional interpretation fixes:
- Letter centering need not remove every position effect.
- Hard voting improves BF16 accuracy over original letters; saying it was worse than doing nothing confused accuracy with the direction of the quantization comparison.
- A large symmetric-rounding deficit does not identify a unique mechanism.
- Mean-logprob scoring is a rotation ensemble, not a direct measurement of knowledge or generated-answer quality.
- Unsupported larger-model generalizations and categorical Q8/Q2 deployment verdicts were removed.
- The original run did include timing measurements; the article now says these accuracy comparisons do not establish deployment performance, instead of saying nothing about latency was ever measured.

See `heldout-recipe-calibration/` for the frozen rule, raw item-level analysis outputs and summary. No new model inference was necessary.
