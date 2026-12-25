"""Publication tables from audited summaries; preserve earlier table assets."""
import json, sys
from pathlib import Path
root=Path(__file__).resolve().parents[1]
out=root/'verification/tables';out.mkdir(exist_ok=True)
load=lambda p:json.loads((root/p).read_text())
c=load('calibration-uncertainty/results.corrected.json')
s=load('scoring-sensitivity/results.json')
r=load('plain-rtn-check/summary.json')
h=load('heldout-recipe-calibration/summary.json')
fmt=lambda v:f"{v['pp']:+.2f} [{v['ci95'][0]:+.2f}, {v['ci95'][1]:+.2f}]"
rows=[('Train → test, fixed offsets',2203,{'pp':c['B1_conditional_offsets_fixed_test']['Q4_minus_BF16_pp']['pp'],'ci95':s['groups']['test']['Q4_K_M']['calibrated_delta_vs_BF16']['ci95']}),('Train → test, refit each draw',2203,c['B1_refit_offsets_each_draw_test']['Q4_minus_BF16_pp']),('Pooled, five-fold cross-fit',4972,c['B2_crossfit']['pooled']['Q4_K_M']['calibrated_delta_vs_BF16']),('Test + validation → train',2203,c['B3_reverse_fit_testval_eval_train']['Q4_calibrated_delta_vs_BF16'])]
lines=['| Calibration check | n | Q4_K_M − BF16, pp [95% CI] |','|---|---:|---:|']+[f'| {name} | {n:,} | {fmt(v)} |' for name,n,v in rows]
(out/'calibration-checked.md').write_text('\n'.join(lines)+'\n')
lines=['| Recipe | Mean logprob, pp [95% CI] | Held-out letter correction, pp [95% CI] |','|---|---:|---:|']
for key,name in [('gguf_q4','Prebuilt Q4_K_M'),('rtn4a','4-bit asymmetric rounding'),('rtn4','4-bit symmetric rounding')]:
 v=s['groups']['test']['Q4_K_M']['soft_delta_vs_BF16'] if key=='gguf_q4' else r['delta_vs_ref'][key]['mean_logprob']
 v={**v,'pp':v.get('pp',v.get('percent'))}
 lines.append(f'| {name} | {fmt(v)} | {fmt(h["delta_vs_reference"][key])} |')
(out/'recipes-heldout.md').write_text('\n'.join(lines)+'\n')
