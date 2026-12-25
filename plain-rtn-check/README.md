# Plain round-to-nearest 4-bit check (no imatrix recipe)

Question: is the Q4 loss measured on the prebuilt imatrix GGUF files a property of "4 bits", or of that recipe?

- Model: Qwen/Qwen3-0.6B, bf16 on CPU in torch (2 threads). Weights of all linear layers inside the transformer blocks are quantized then dequantized (fake quantization); embeddings and output head stay bf16. This measures rounding error only, not file size or speed.
- Variants: `ref` (unquantized), `rtn4` (symmetric round-to-nearest, 4-bit, block 32), `rtn3` (same, 3-bit), `rtn4a` (asymmetric min/max, 4-bit, block 32; added after seeing the `rtn4` result, see `../PLAN.md`).
- Items: all 2,203 test-split questions of the earlier larger comparison (`../quant-ladder-logprob/results/items.json`). Same prompt, four cyclic option rotations, next-token log probability of A/B/C/D.
- Endpoints (rules frozen in `../PLAN.md`): four-rotation mean logprob (primary), letter-centred single order (label-free), original-order argmax. Paired bootstrap, 20,000 draws, seed 20261025.
- Files: `run_rtn.py` (scoring, resumable), `analyze_rtn.py` -> `summary.json`, `make_figure.py` -> `delta-by-recipe.png`, `figure_data.json`, `make_tables.py` -> `table-*.md/png`, `scores_*.jsonl` (raw per-item letter log probabilities), `log_*.txt`.

## Results (test split, n = 2,203)
See `table-accuracy.png` and `table-deltas.png`.
- Harness check: bf16 here vs the saved GGUF BF16: mean-logprob accuracy 78.85% vs 79.30%; 98.6% identical predictions; difference -0.45 pp (95% CI -0.86 to -0.05).
- Mean-logprob, variant minus reference: asymmetric 4-bit -3.22 pp (-4.63, -1.82); symmetric 4-bit -8.94 (-10.80, -7.08); symmetric 3-bit -52.66 (-55.06, -50.20). All "loss of at least 1 pp supported".
- Original letters: asymmetric 4-bit +7.99 (+6.54, +9.49), i.e. the same spurious gain as Q4_K_M (+9.03); symmetric 4-bit -14.21 because it picks A on 99% of questions.
- The "no loss beyond 1 pp" label printed for the asymmetric original-letter endpoint in `summary.json` is a mechanical consequence of a positive interval; it is not a claim of equivalence.

## Limits
One model, fake quantization (no real kernels), recipes written by hand and not equal to llama.cpp K-quants (no super-blocks, no mixed precision, no importance matrix). The question is about direction and size of recipe effects, not a ranking of recipes.

## Calibration scope and current tables

The letter-centred column in the original recipe tables fits offsets on those same test questions. It is not the train-fitted estimate in the scoring comparison. `table-accuracy.clarified.md` and `table-deltas.clarified.md` make that fit population explicit; `table-calibration.corrected.md` uses observed point estimates from the corrected calibration summary. Earlier tables are preserved. See `../heldout-recipe-calibration/` for the matched held-out control: negative directions survive, but the asymmetric versus prebuilt recipe ranking is unresolved with this scorer.
