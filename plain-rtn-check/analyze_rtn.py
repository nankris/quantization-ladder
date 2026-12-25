"""Endpoints for the plain round-to-nearest check (rules frozen in ../PLAN.md, 2026-10-25 section)."""
import json, sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent; src=here.parent/'quant-ladder-logprob/results'
variants=[v for v in ['ref','rtn4','rtn3','rtn4a'] if (here/f'scores_{v}.jsonl').exists() and sum(1 for _ in open(here/f'scores_{v}.jsonl'))>=2203]
rng=np.random.default_rng(20261025); B=20000
def load(p):
    rows=[json.loads(l) for l in open(p)]; return rows
def arrays(rows):
    ids=[r['id'] for r in rows]; gold=np.array(['ABCD'.index(r['gold']) for r in rows])
    sc=np.array([[x['letter_logprobs'] for x in r['rotations']] for r in rows]); orders=np.array([[x['order'] for x in r['rotations']] for r in rows])
    aligned=np.take_along_axis(sc,np.argsort(orders,axis=2),axis=2).mean(1)
    return ids,gold,sc,aligned
data={}
for v in variants: data[v]=arrays(load(here/f'scores_{v}.jsonl'))
ids=data['ref'][0]; n=len(ids); gold=data['ref'][1]
for v in variants: assert data[v][0]==ids
# saved GGUF BF16 on the same items
g={r['id']:r for r in map(json.loads,open(src/'confirm_BF16.jsonl'))}
gg=[g[i] for i in ids]; g_sc=np.array([[x['letter_logprobs'] for x in r['rotations']] for r in gg]); g_al=np.array([r['aligned_mean_logprobs'] for r in gg])
data['gguf_bf16']=(ids,gold,g_sc,g_al)
def endpoints(v):
    _,_,sc,al=data[v]
    return {'mean_logprob':(al.argmax(1)==gold).astype(float),
            'centred_single_order':((sc[:,0]-sc[:,0].mean(0)).argmax(1)==gold).astype(float),
            'original_letters':(sc[:,0].argmax(1)==gold).astype(float)}
E={v:endpoints(v) for v in data}
def ci(x):
    x=np.asarray(x); d=rng.multinomial(len(x),np.ones(len(x))/len(x),size=B)@x/len(x)*100
    return {'pp':float(x.mean()*100),'ci95':np.quantile(d,[.025,.975]).tolist()}
out={'n':n,'seed':20261025,'draws':B,'accuracy':{},'delta_vs_ref':{},'harness_check':{}}
for v in data:
    out['accuracy'][v]={k:ci(a) for k,a in E[v].items()}
for v in variants:
    if v=='ref': continue
    out['delta_vs_ref'][v]={}
    for k in E[v]:
        r=ci(E[v][k]-E['ref'][k]); hi,lo=r['ci95'][1],r['ci95'][0]
        r['label']='loss >=1pp supported' if hi<-1 else ('no loss beyond 1pp' if lo>-1 else 'inconclusive vs 1pp margin'); out['delta_vs_ref'][v][k]=r
for k in E['ref']: out['harness_check'][k+'_ref_minus_gguf_bf16']=ci(E['ref'][k]-E['gguf_bf16'][k])
out['harness_check']['identical_mean_logprob_prediction_fraction']=float((data['ref'][3].argmax(1)==data['gguf_bf16'][3].argmax(1)).mean())
# letter frequency of original-order argmax
out['picked_A_fraction_original']={v:float((data[v][2][:,0].argmax(1)==0).mean()) for v in data}; out['gold_A_fraction']=float((gold==0).mean())
(here/'summary.json').write_text(json.dumps(out,indent=2)); print(json.dumps(out,indent=1))
