"""Preserve archived bootstrap distributions; report observed point estimates."""
from pathlib import Path
import json
root=Path(__file__).resolve().parents[1]
c=json.loads((root/'calibration-uncertainty/results.json').read_text())
# The original analysis has been rerun byte-for-value apart from timing.
# Observed accuracies are already in that summary; no bootstrap mean is an estimator here.
point=c['train_to_test_point_delta_Q4']
for key in ('B1_refit_offsets_each_draw_test','B1_conditional_offsets_fixed_test'):
    for fmt,r in c[key].items():
        r['bootstrap_mean_pp']=r.pop('mean')
        r['pp']=c['train_to_test_point']['Q4_K_M' if fmt.startswith('Q4') else 'Q3_K_M']-c['train_to_test_point']['BF16']
for group,r in c['B2_crossfit'].items():
    for fmt,v in r.items():
        if not isinstance(v,dict) or fmt=='BF16': continue
        for mode,acc in [('orig','orig_acc'),('calibrated','calibrated_acc')]:
            est=v[mode+'_delta_vs_BF16']; est['bootstrap_mean_pp']=est.pop('mean')
            est['pp']=v[acc]-r['BF16'][acc]
r=c['B3_reverse_fit_testval_eval_train']
r['Q4_calibrated_delta_vs_BF16']['bootstrap_mean_pp']=r['Q4_calibrated_delta_vs_BF16'].pop('mean')
r['Q4_calibrated_delta_vs_BF16']['pp']=r['acc']['Q4_K_M']-r['acc']['BF16']
pooled=json.loads((root/'quant-ladder-logprob/results/items.json').read_text())
rows={f:[json.loads(l) for l in (root/f'quant-ladder-logprob/results/confirm_{f}.jsonl').open()] for f in ('BF16','Q4_K_M')}
import numpy as np
tr=np.array([i['split']=='train' for i in pooled]); gold=np.array(['ABCD'.index(i['gold']) for i in pooled])
p={f:np.array([r['rotations'][0]['letter_logprobs'] for r in rs]).argmax(1) for f,rs in rows.items()}
r['Q4_original_delta_vs_BF16']['bootstrap_mean_pp']=r['Q4_original_delta_vs_BF16'].pop('mean')
r['Q4_original_delta_vs_BF16']['pp']=float(((p['Q4_K_M'][tr]==gold[tr]).astype(int)-(p['BF16'][tr]==gold[tr]).astype(int)).mean()*100)
c['note']='Observed point estimates; archived bootstrap means retained explicitly. Intervals unchanged.'
(root/'calibration-uncertainty/results.corrected.json').write_text(json.dumps(c,indent=2)+'\n')
print('Corrected point estimates',point)
