"""Matched held-out letter calibration; decision rules in ../PLAN.md."""
import os
for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '2'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import hashlib, json, resource, time
from pathlib import Path
import numpy as np
start = time.monotonic()
out = Path(__file__).resolve().parent
root = out.parent
items_path = root / 'quant-ladder-logprob/results/items.json'
items = [r for r in json.loads(items_path.read_text()) if r['split'] == 'test']
ids = [r['id'] for r in items]
gold = np.array(['ABCD'.index(r['gold']) for r in items])
n = len(ids)
assert n == 2203 and len(set(ids)) == n
folds = np.empty(n, int)
folds[np.random.default_rng(20261026).permutation(n)] = np.arange(n) % 5
paths = {'gguf_bf16': 'quant-ladder-logprob/results/confirm_BF16.jsonl',
         'gguf_q4': 'quant-ladder-logprob/results/confirm_Q4_K_M.jsonl',
         **{v: f'plain-rtn-check/scores_{v}.jsonl' for v in ('ref','rtn4a','rtn4','rtn3')}}
S, pred, offsets, endpoints, hashes = {}, {}, {}, {}, {}
hashes[str(items_path.relative_to(root))] = hashlib.sha256(items_path.read_bytes()).hexdigest()
for name, path in paths.items():
    p = root / path
    hashes[path] = hashlib.sha256(p.read_bytes()).hexdigest()
    all_rows = [json.loads(line) for line in p.open()]
    lookup = {r['id']: r for r in all_rows}
    assert len(lookup) == len(all_rows)
    rows = [lookup[i] for i in ids]
    assert [r['gold'] for r in rows] == [r['gold'] for r in items]
    scores = np.array([[x['letter_logprobs'] for x in r['rotations']] for r in rows])
    orders = np.array([[x['order'] for x in r['rotations']] for r in rows])
    assert scores.shape == (n,4,4) and np.isfinite(scores).all()
    assert np.all(orders[:,0] == np.arange(4))
    aligned = np.take_along_axis(scores,np.argsort(orders,axis=2),axis=2).mean(1)
    if 'aligned_mean_logprobs' in rows[0]:
        assert np.allclose(aligned, [r['aligned_mean_logprobs'] for r in rows],atol=1e-10,rtol=0)
    S[name] = scores[:,0]
    pred[name] = np.empty(n, int)
    offsets[name] = []
    for fold in range(5):
        fit = folds != fold
        offset = S[name][fit].mean(0)
        offsets[name].append(offset.tolist())
        pred[name][~fit] = (S[name][~fit] - offset).argmax(1)
    endpoints[name] = {'heldout_calibration': (pred[name] == gold).astype(int),
                       'original_letters': (scores[:,0].argmax(1)==gold).astype(int),
                       'mean_logprob': (aligned.argmax(1)==gold).astype(int)}
rng = np.random.default_rng(20261026)
def estimate(values):
    values = np.asarray(values)
    unique, counts = np.unique(values, return_counts=True)
    draws = rng.multinomial(n, counts/n, size=20000) @ unique / n * 100
    return {'pp': float(values.mean()*100), 'ci95': np.quantile(draws,[.025,.975]).tolist()}
res = {'n':n, 'folds':5, 'seed':20261026, 'draws':20000, 'source_sha256':hashes,
       'offsets':offsets, 'accuracy':{}, 'delta_vs_reference':{}, 'paired_recipe_loss_difference':{}}
for name in paths:
    res['accuracy'][name] = {k:estimate(v) for k,v in endpoints[name].items()}
D = {}
for name, ref in [('gguf_q4','gguf_bf16'),('rtn4a','ref'),('rtn4','ref'),('rtn3','ref')]:
    D[name] = endpoints[name]['heldout_calibration'] - endpoints[ref]['heldout_calibration']
    r = estimate(D[name])
    r['reference'] = ref
    r['direction_survives'] = r['ci95'][1] < 0
    r['loss_beyond_one_pp_supported'] = r['ci95'][1] < -1
    res['delta_vs_reference'][name] = r
for name in ('rtn4a','rtn4'):
    res['paired_recipe_loss_difference'][name+'_minus_gguf_q4'] = estimate(D[name]-D['gguf_q4'])
with (out/'per_item.jsonl').open('w') as f:
    for j,item in enumerate(items):
        row = {'id':item['id'], 'gold':int(gold[j]), 'fold':int(folds[j]), 'formats':{}}
        for name in paths:
            row['formats'][name] = {'original_letter_logprobs':S[name][j].tolist(),
                'prediction':int(pred[name][j]), **{k:int(v[j]) for k,v in endpoints[name].items()}}
        f.write(json.dumps(row)+'\n')
res['seconds'] = time.monotonic()-start
res['peak_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
(out/'summary.json').write_text(json.dumps(res,indent=2)+'\n')
print(json.dumps({k:res[k] for k in ('n','delta_vs_reference','paired_recipe_loss_difference','seconds','peak_rss_mib')},indent=2))
