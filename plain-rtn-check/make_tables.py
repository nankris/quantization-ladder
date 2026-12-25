"""Markdown tables for the post from summary.json and the calibration-uncertainty results."""
import json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent; src=here.parent/'quant-ladder-logprob/results'
s=json.load(open(here/'summary.json')); fd=json.load(open(here/'figure_data.json'))
items=[x for x in json.load(open(src/'items.json')) if x['split']=='test']; ids=[x['id'] for x in items]
def gacc(fmt):
    rows={r['id']:r for r in map(json.loads,open(src/f'confirm_{fmt}.jsonl'))}; rows=[rows[i] for i in ids]
    gold=np.array(['ABCD'.index(r['gold']) for r in rows]); sc=np.array([r['rotations'][0]['letter_logprobs'] for r in rows]); al=np.array([r['aligned_mean_logprobs'] for r in rows])
    return {'original_letters':(sc.argmax(1)==gold).mean()*100,'centred_single_order':((sc-sc.mean(0)).argmax(1)==gold).mean()*100,'mean_logprob':(al.argmax(1)==gold).mean()*100}
acc={'GGUF BF16':gacc('BF16'),'GGUF Q4_K_M':gacc('Q4_K_M')}
for v,l in [('ref','bf16, this harness'),('rtn4a','4-bit asymmetric RTN'),('rtn4','4-bit symmetric RTN'),('rtn3','3-bit symmetric RTN')]: acc[l]={k:x['pp'] for k,x in s['accuracy'][v].items()}
def d(x): return f"{x['pp']:+.2f} [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}]"
L=['| Variant | Original letters | Letter-centred (test-fitted) | 4-rotation mean logprob |','|---|---:|---:|---:|']
for k in ['GGUF BF16','GGUF Q4_K_M','bf16, this harness','4-bit asymmetric RTN','4-bit symmetric RTN','3-bit symmetric RTN']:
    L.append(f"| {k} | {acc[k]['original_letters']:.1f}% | {acc[k]['centred_single_order']:.1f}% | {acc[k]['mean_logprob']:.1f}% |")
(here/'table-accuracy.clarified.md').write_text('\n'.join(L)+'\n')
L=['| 4-bit variant vs its bf16 reference | Original letters | Letter-centred (test-fitted) | 4-rotation mean logprob |','|---|---:|---:|---:|']
for k,key in [('Q4_K_M (imatrix GGUF)',None),('4-bit asymmetric RTN','rtn4a'),('4-bit symmetric RTN','rtn4')]:
    r=fd[k]; L.append(f"| {k} | {d(r['original_letters'])} | {d(r['centred_single_order'])} | {d(r['mean_logprob'])} |")
r=s['delta_vs_ref']['rtn3']; L.append(f"| 3-bit symmetric RTN | {d(r['original_letters'])} | {d(r['centred_single_order'])} | {d(r['mean_logprob'])} |")
(here/'table-deltas.clarified.md').write_text('\n'.join(L)+'\n')
c=json.load(open(here.parent/'calibration-uncertainty/results.corrected.json'))
f=lambda x:f"{x['pp']:+.2f} [{x['ci95'][0]:+.2f}, {x['ci95'][1]:+.2f}]"
B2=c['B2_crossfit']
L=['| Q4_K_M minus BF16, letter-calibrated | n | Δ pp [95% CI] |','|---|---:|---:|',
 f"| Test only, offsets fitted once on train (fixed) | 2,203 | {f(c['B1_conditional_offsets_fixed_test']['Q4_minus_BF16_pp'])} |",
 f"| Test only, offsets refitted in every bootstrap draw | 2,203 | {f(c['B1_refit_offsets_each_draw_test']['Q4_minus_BF16_pp'])} |",
 f"| All items, 5-fold cross-fitted offsets | 4,972 | {f(B2['pooled']['Q4_K_M']['calibrated_delta_vs_BF16'])} |",
 f"| Train split, cross-fitted | 2,203 | {f(B2['train']['Q4_K_M']['calibrated_delta_vs_BF16'])} |",
 f"| Validation split, cross-fitted | 566 | {f(B2['validation']['Q4_K_M']['calibrated_delta_vs_BF16'])} |",
 f"| Test split, cross-fitted | 2,203 | {f(B2['test']['Q4_K_M']['calibrated_delta_vs_BF16'])} |",
 f"| Train, offsets fitted on test+validation | 2,203 | {f(c['B3_reverse_fit_testval_eval_train']['Q4_calibrated_delta_vs_BF16'])} |",
 f"| *Same items, uncorrected original letters (all items)* | 4,972 | {f(B2['pooled']['Q4_K_M']['orig_delta_vs_BF16'])} |"]
(here/'table-calibration.corrected.md').write_text('\n'.join(L)+'\n'); print(open(here/'table-accuracy.clarified.md').read(),open(here/'table-deltas.clarified.md').read(),open(here/'table-calibration.corrected.md').read())
