# Letter-bias scoring ablations

Exploratory CPU experiments on preserved Qwen3-0.6B ARC-Easy scores. The frozen design is in [PLAN.md](../PLAN.md). No model inference is repeated and no additional independent questions are introduced.

Run `OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false python scoring-sensitivity/analyze.py` from the repository root. Use `--pilot` for a 32-item integrity/timing check. Results are written separately from all earlier data. Calibration uses train scores only, separately by format, without labels. Test intervals condition on that calibration.

## Results
On 2,203 test items, Q4 minus BF16 is +9.03 pp [7.63, 10.44] for original-order scores; -2.72 pp [-4.22, -1.27] after train-fitted calibration; +8.93 pp [7.61, 10.24] for hard votes; and -1.68 pp [-2.81, -0.54] for mean logprobs. All intervals are paired percentile 95% bootstrap intervals. The last interval crosses the -1 pp margin.

`results.json` contains estimates, intervals, offsets, source hashes, runtime and memory. `results-items.jsonl` preserves all derived item-level outcomes. `pilot.json` and `pilot-items.jsonl` preserve the 32-item timing/integrity check. `test-table.md` and `test-table.png` present the test comparison. New bootstrap randomness can slightly change endpoints relative to earlier saved intervals; point estimates agree exactly. Full computation took 1.73 seconds with peak RSS 93.9 MiB, excluding interpreter startup and rendering.
