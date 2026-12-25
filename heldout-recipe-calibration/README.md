# Held-out letter calibration across recipes

The earlier recipe tables fitted letter offsets on the same test questions they evaluated. This saved-output control uses identical held-out folds for every recipe, so offsets always come from other questions. Rules were written in `../PLAN.md`, under `2026-10-26 second pass`, before scoring.

All 2,203 test questions are included. Five folds, seed 20261026, no labels used to fit offsets. GGUF Q4_K_M is compared with GGUF BF16; Torch round-to-nearest variants are compared with Torch BF16. Primary endpoints are the three 4-bit calibrated differences. The symmetric 3-bit endpoint is descriptive. Intervals use 20,000 paired question-bootstrap draws and condition on fitted fold offsets.

| Variant | Difference from reference, pp | 95% CI | Negative direction? | Beyond one point? |
|---|---:|---:|---|---|
| Prebuilt Q4_K_M | -2.86 | [-4.36, -1.41] | Yes | Yes |
| Asymmetric 4-bit rounding | -2.09 | [-3.86, -0.32] | Yes | Inconclusive |
| Symmetric 4-bit rounding | -27.78 | [-29.96, -25.56] | Yes | Yes |
| Symmetric 3-bit rounding | -46.75 | [-49.39, -44.17] | Yes | Yes |

The paired difference between the asymmetric recipe's loss and the GGUF recipe's loss is +0.77 pp [-1.13, +2.68]. This does not establish which has the smaller loss under held-out calibration. The symmetric recipe's corresponding contrast is -24.92 pp [-27.33, -22.51]. These comparisons remain confounded by runtime and quantization layout; they do not isolate the importance matrix.

`analyze.py` reconstructs scores and validates item/label alignment and rotation mapping. `per_item.jsonl` saves each item's fold, original score vectors, predictions and correctness. `summary.json` includes observed estimates, intervals, offsets, source SHA-256 hashes, timing and peak resident memory. Original model scores stay in their source folders.

Run from the repository root:

```sh
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
python heldout-recipe-calibration/analyze.py
```

Measured analysis time: 0.77 seconds; peak resident memory: 107.58 MiB. No model inference, network requests or GPU use. This is an exploratory reanalysis of existing scores, not an independent model replication. Conditional intervals omit offset-refit uncertainty; no claim of general recipe superiority follows.
