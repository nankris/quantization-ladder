# quantization-ladder

GGUF quantization ladder on Qwen3-0.6B with ARC-Easy, in two evaluations. Each folder has its own README, code, raw results, charts and verdict.

- [`original-run`](original-run/): GGUF quantization ladder for Qwen3-0.6B on ARC-Easy (constrained letter scoring), **PROVEN under the preregistered constrained-scoring rule**
- [`quant-ladder-logprob`](quant-ladder-logprob/): the same ladder re-tested with likelihood scoring and option rotation on fresh questions, **DISPROVEN** (see its [STATUS.md](quant-ladder-logprob/STATUS.md))
- [`issues-found`](issues-found/): issues raised by an independent review of both studies

Large artifacts excluded from git are attached to release [`v1-data`](https://github.com/nankris/quantization-ladder/releases/tag/v1-data); see [RELEASE_ASSETS.md](RELEASE_ASSETS.md).

The original constrained-scoring verdict is not evidence of improved general capability. See [scoring-sensitivity](scoring-sensitivity/) for train-fitted calibration and hard-vote ablations: the scoring rule reverses the Q4/BF16 ranking on the same test questions.

[Held-out recipe calibration](heldout-recipe-calibration/) uses shared folds across rounding recipes. All three 4-bit losses remain negative, but asymmetric rounding and prebuilt Q4_K_M are not clearly separated under this scorer. The [numerical audit](verification/number_audit_2026-10-26.md) traces manuscript and figure values to saved outputs; it also corrects calibration point estimates and the rounded one-point threshold interpretation.

## License

Code and documentation in this repository are released under the [MIT License](LICENSE).
