"""Calibration-uncertainty check on saved original-order letter scores (no new inference).
B1 refits letter offsets inside each bootstrap draw; B2 cross-fits over all items; B3 fits on test+validation, scores train."""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='2'
import json, time
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]; src=root/'quant-ladder-logprob/results'; out=Path(__file__).resolve().parent
items=json.loads((src/'items.json').read_text()); n=len(items)
gold=np.array(['ABCD'.index(i['gold']) for i in items]); split=np.array([i['split'] for i in items])
fmts=['BF16','Q8_0','Q4_K_M','Q3_K_M','Q2_K']; S={}
for f in fmts:
    rows=[json.loads(l) for l in (src/f'confirm_{f}.jsonl').open()]
    assert [r['id'] for r in rows]==[i['id'] for i in items]
    S[f]=np.array([r['rotations'][0]['letter_logprobs'] for r in rows]); assert list(r['rotations'][0]['order'] for r in rows[:1])==[[0,1,2,3]]
rng=np.random.default_rng(20261025); B=20000
def ci(x, point): return {'pp':float(point),'bootstrap_mean_pp':float(np.mean(x)),'ci95':np.quantile(x,[.025,.975]).tolist()}
def fit_eval(fit_idx, ev_idx):
    """accuracy per format when offsets come from fit_idx and are applied to ev_idx"""
    return {f:((S[f][ev_idx]-S[f][fit_idx].mean(0)).argmax(1)==gold[ev_idx]).astype(float) for f in fmts}
res={'seed':20261025,'draws':B}
tr=np.where(split=='train')[0]; va=np.where(split=='validation')[0]; te=np.where(split=='test')[0]
res['n']={'train':len(tr),'validation':len(va),'test':len(te)}
# point estimates, fit on train, eval on test (reproduces earlier calibrated endpoint)
base=fit_eval(tr,te); res['train_to_test_point']={f:float(base[f].mean()*100) for f in fmts}
res['train_to_test_point_delta_Q4']=float((base['Q4_K_M']-base['BF16']).mean()*100)
# B1: offsets refit inside every draw (train resampled for offsets, test resampled for evaluation)
t0=time.time(); d=np.empty(B); dq3=np.empty(B)
for b in range(B):
    ti=rng.choice(tr,len(tr)); ei=rng.choice(te,len(te))
    a={f:((S[f][ei]-S[f][ti].mean(0)).argmax(1)==gold[ei]) for f in ('BF16','Q4_K_M','Q3_K_M')}
    d[b]=(a['Q4_K_M'].mean()-a['BF16'].mean())*100; dq3[b]=(a['Q3_K_M'].mean()-a['BF16'].mean())*100
res['B1_refit_offsets_each_draw_test']={'Q4_minus_BF16_pp':ci(d, res['train_to_test_point_delta_Q4']),'Q3_minus_BF16_pp':ci(dq3, (base['Q3_K_M']-base['BF16']).mean()*100)}
# conditional version for comparison (offsets fixed)
diff=base['Q4_K_M']-base['BF16']; draw=rng.multinomial(len(te),np.ones(len(te))/len(te),size=B)@diff/len(te)*100
res['B1_conditional_offsets_fixed_test']={'Q4_minus_BF16_pp':ci(draw, diff.mean()*100)}
# B2: 5-fold cross-fit over all items, stratified by split
folds=np.empty(n,int)
for s in ('train','validation','test'):
    idx=np.where(split==s)[0]; folds[rng.permutation(idx)]=np.arange(len(idx))%5
cal={f:np.zeros(n) for f in fmts}
for k in range(5):
    ev=np.where(folds==k)[0]; fit=np.where(folds!=k)[0]; r=fit_eval(fit,ev)
    for f in fmts: cal[f][ev]=r[f]
orig={f:(S[f].argmax(1)==gold).astype(float) for f in fmts}
def paired(x,mask):
    v=x[mask]; draw=rng.multinomial(len(v),np.ones(len(v))/len(v),size=B)@v/len(v)*100; return ci(draw, v.mean()*100)
res['B2_crossfit']={}
for name,mask in [('pooled',np.ones(n,bool)),('train',split=='train'),('validation',split=='validation'),('test',split=='test')]:
    r={'n':int(mask.sum())}
    for f in fmts:
        r[f]={'orig_acc':float(orig[f][mask].mean()*100),'calibrated_acc':float(cal[f][mask].mean()*100)}
        if f!='BF16':
            r[f]['orig_delta_vs_BF16']=paired(orig[f]-orig['BF16'],mask); r[f]['calibrated_delta_vs_BF16']=paired(cal[f]-cal['BF16'],mask)
    res['B2_crossfit'][name]=r
# B3: fit on test+validation, evaluate on train
fit=np.concatenate([te,va]); r3=fit_eval(fit,tr); o3={f:orig[f][tr] for f in fmts}
res['B3_reverse_fit_testval_eval_train']={'n_eval':len(tr),'acc':{f:float(r3[f].mean()*100) for f in fmts},
  'Q4_calibrated_delta_vs_BF16':ci(rng.multinomial(len(tr),np.ones(len(tr))/len(tr),size=B)@(r3['Q4_K_M']-r3['BF16'])/len(tr)*100, (r3['Q4_K_M']-r3['BF16']).mean()*100),
  'Q4_original_delta_vs_BF16':ci(rng.multinomial(len(tr),np.ones(len(tr))/len(tr),size=B)@(o3['Q4_K_M']-o3['BF16'])/len(tr)*100, (o3['Q4_K_M']-o3['BF16']).mean()*100)}
res['seconds']=time.time()-t0
(out/'results.recomputed.json').write_text(json.dumps(res,indent=2)); print(json.dumps(res,indent=1)[:6000])
