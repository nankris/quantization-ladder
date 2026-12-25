# Issues found

Issues raised by an independent read-only review of this repo on 21 Oct 2026. One file per issue.

| file | study | issue | status |
|---|---|---|---|
| [01-broken-metric-forced-letter-logit-argmax-with-seve.md](01-broken-metric-forced-letter-logit-argmax-with-seve.md) | original run | Broken metric: forced-letter logit argmax with severe position bias | Open, documented |
| [02-the-joint-hypothesis-was-passed-on-an-artifact.md](02-the-joint-hypothesis-was-passed-on-an-artifact.md) | original run | The joint hypothesis was passed on an artifact | Open, documented |
| [03-n-150-is-underpowered-for-a-2-pp-margin.md](03-n-150-is-underpowered-for-a-2-pp-margin.md) | original run | n=150 is underpowered for a 2 pp margin | Open, documented |
| [04-single-model-single-prompt-single-dataset-subset.md](04-single-model-single-prompt-single-dataset-subset.md) | original run | Single model, single prompt, single dataset subset | Open, documented |
| [05-quant-recipe.md](05-quant-recipe.md) | original run | Quant recipe | Open, documented |
| [06-retention-ratio-100-is-nonsensical-as-a-kept-x-of-.md](06-retention-ratio-100-is-nonsensical-as-a-kept-x-of-.md) | original run | Retention ratio >100% is nonsensical as a "kept X% of accuracy" claim, and the headline... | Open, documented |
| [07-process.md](07-process.md) | original run | Process | Open, documented |
| [08-verdict-hinges-on-the-margin-choice.md](08-verdict-hinges-on-the-margin-choice.md) | rerun | Verdict hinges on the margin choice | Open, documented |
| [09-underpowered-by-design.md](09-underpowered-by-design.md) | rerun | Underpowered by design | Open, documented |
| [10-population-change.md](10-population-change.md) | rerun | Population change | Open, documented |
| [11-the-primary-metric-is-a-latent-knowledge-measure.md](11-the-primary-metric-is-a-latent-knowledge-measure.md) | rerun | The primary metric is a latent-knowledge measure, | Open, documented |
| [12-rotation-averaging-is-also-a-4x-permutation-ensemb.md](12-rotation-averaging-is-also-a-4x-permutation-ensemb.md) | rerun | Rotation-averaging is also a 4x permutation ensemble | Open, documented |
| [13-single-model.md](13-single-model.md) | rerun | Single model | Open, documented |
| [14-concurrency.md](14-concurrency.md) | rerun | Concurrency | Open, documented |

- [Hard voting and score averaging measure different behavior](15-hard-voting-and-score-averaging-measure-different-behavior.md): new paired ablations; interpretation corrected, generalization remains limited.
- [Recipe confound tested; calibration interval now includes refit uncertainty](16-recipe-confound-and-calibration-uncertainty.md): plain RTN 4-bit loses 3.2 to 8.9 pp vs 1.7 pp for imatrix Q4_K_M; calibrated loss survives refit and cross-fitting.
- [Calibration estimates and rounded margin](17-calibration-estimates-and-rounded-margin.md): observed estimates replace bootstrap means; unrounded upper bound does not clear the one-point margin.
- [Calibration populations and recipe ranking](18-calibration-populations-and-recipe-ranking.md): train-fitted and test-fitted correction distinguished; matched held-out control weakens the general recipe-ranking claim.
