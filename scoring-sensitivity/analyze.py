import os
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[key]='2'
os.environ['TOKENIZERS_PARALLELISM']='false'
import json, hashlib, time, sys, resource
from pathlib import Path
import numpy as np
start=time.monotonic(); root=Path(__file__).resolve().parents[1]; out=Path(__file__).resolve().parent
pilot='--pilot' in sys.argv
src=root/'quant-ladder-logprob/results'
items=json.loads((src/'items.json').read_text()); items=items[:32] if pilot else items
n=len(items); gold=np.array(['ABCD'.index(i['gold']) for i in items]); splits=np.array([i['split'] for i in items])
rng=np.random.default_rng(20261024)
def estimate(values):
    values=np.asarray(values); unique,counts=np.unique(values,return_counts=True)
    draws=rng.multinomial(len(values),counts/len(values),size=20000)@unique/len(values)*100
    return {'n':len(values),'percent':float(values.mean()*100),'ci95':np.quantile(draws,[.025,.975]).tolist()}
formats=['BF16','Q8_0','Q4_K_M','Q3_K_M','Q2_K']; data={}; records=[]; hashes={}; offsets={}
for fmt in formats:
    path=src/f'confirm_{fmt}.jsonl'; hashes[str(path.relative_to(root))]=hashlib.sha256(path.read_bytes()).hexdigest()
    rows=[]
    with path.open() as f:
        for line in f:
            rows.append(json.loads(line))
            if pilot and len(rows)==32: break
    assert len(rows)==n and [r['id'] for r in rows]==[i['id'] for i in items]
    assert [r['gold'] for r in rows]==[i['gold'] for i in items]
    scores=np.array([[r['letter_logprobs'] for r in row['rotations']] for row in rows]); assert np.isfinite(scores).all()
    orders=np.array([[r['order'] for r in row['rotations']] for row in rows]); wins=scores.argmax(2)
    identity=np.take_along_axis(orders,wins[:,:,None],axis=2)[:,:,0]
    aligned=np.take_along_axis(scores,np.argsort(orders,axis=2),axis=2).mean(1)
    assert np.allclose(aligned,[r['aligned_mean_logprobs'] for r in rows],atol=1e-10,rtol=0)
    soft=aligned.argmax(1); assert list(soft==gold)==[bool(r['correct']) for r in rows]
    votes=(identity[:,:,None]==np.arange(4)[None,None,:]).sum(1); tied=votes==votes.max(1)[:,None]
    hard=tied[np.arange(n),gold]/tied.sum(1)
    train=splits=='train'
    offset=scores[train,0].mean(0) if train.any() else np.zeros(4)
    offsets[fmt]=offset.tolist(); calibrated=(scores[:,0]-offset).argmax(1)
    data[fmt]={'original':(wins[:,0]==gold).astype(float),'rotation_mean':(identity==gold[:,None]).mean(1),'hard_vote':hard,'soft':(soft==gold).astype(float),'calibrated':(calibrated==gold).astype(float),'same_letter':(wins==wins[:,:1]).all(1).astype(float)}
    for j,item in enumerate(items): records.append({'id':item['id'],'split':item['split'],'format':fmt,**{k:float(v[j]) for k,v in data[fmt].items()},'calibrated_prediction':'ABCD'[calibrated[j]]})
summary={'exploratory':True,'bootstrap_draws':20000,'seed':20261024,'source_sha256':hashes,'calibration_offsets':offsets,'calibration_n':int((splits=='train').sum()),'groups':{}}
for group,mask in [('pooled',np.ones(n,dtype=bool)),('test',splits=='test')]:
    if not mask.any(): continue
    result={}
    for fmt in formats:
        d=data[fmt]; result[fmt]={k:estimate(v[mask]) for k,v in d.items() if k!='calibrated' or group=='test'}
        for metric in ['original','rotation_mean','hard_vote','soft']+(['calibrated'] if group=='test' else []): result[fmt][metric+'_delta_vs_BF16']=estimate((d[metric]-data['BF16'][metric])[mask])
        result[fmt]['soft_minus_hard']=estimate((d['soft']-d['hard_vote'])[mask])
        same=mask & d['same_letter'].astype(bool)
        if same.any(): result[fmt]['soft_when_same_letter']=estimate(d['soft'][same])
    summary['groups'][group]=result
summary['runtime_seconds']=time.monotonic()-start; summary['peak_rss_mib']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
prefix='pilot' if pilot else 'results'
(out/f'{prefix}.json').write_text(json.dumps(summary,indent=2))
with (out/f'{prefix}-items.jsonl').open('w') as f:
    for r in records: f.write(json.dumps(r)+'\n')
print(json.dumps({'n':n,'seconds':summary['runtime_seconds'],'peak_rss_mib':summary['peak_rss_mib']}))
if not pilot:
    lines=['| Scoring rule | BF16 accuracy | Q4 accuracy | Q4 − BF16 (95% CI), pp |','|---|---:|---:|---:|']
    for key,label in [('original','Original letters'),('calibrated','Train-calibrated letters'),('hard_vote','Four-rotation hard vote'),('soft','Four-rotation mean logprob')]:
        b=summary['groups']['test']['BF16'][key]; q=summary['groups']['test']['Q4_K_M'][key]; d=summary['groups']['test']['Q4_K_M'][key+'_delta_vs_BF16']
        lines.append(f"| {label} | {b['percent']:.2f}% | {q['percent']:.2f}% | {d['percent']:+.2f} [{d['ci95'][0]:+.2f}, {d['ci95'][1]:+.2f}] |")
    (out/'test-table.md').write_text('\n'.join(lines)+'\n')
