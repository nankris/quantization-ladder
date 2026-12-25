# Hard voting does not reproduce the score-averaging correction

## Evidence
`scoring-sensitivity/results.json` reconstructs saved scores and compares frozen exploratory endpoints. On 2,203 test questions, hard voting gives Q4 minus BF16 +8.93 pp (95% CI +7.61 to +10.24), whereas mean-logprob scoring gives -1.68 pp (-2.81 to -0.54). BF16 chooses the same letter across all four rotations on 2,932/4,972 pooled items. These yield four different answer identities and a hard-vote tie.

## Impact
Rotating options is not by itself a sufficient scoring correction. The averaged score measures recoverable ranking information, not ordinary forced-letter accuracy. Calling the result simply balanced accuracy hides this distinction.

## Fix/status
The new analysis reports hard-vote ties fractionally and distinguishes score averaging from voting. A train-only fitted letter correction reverses the test comparison without four-pass ensembling: -2.72 pp (-4.22 to -1.27). This remains exploratory, conditions on the calibration fit, and cannot isolate pure bit-width effects. Earlier raw data and results remain unchanged.
