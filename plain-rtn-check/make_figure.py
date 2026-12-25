"""Q4-style variant minus its own full-precision reference, three scorers (test split, n=2,203). Writes figure_data.json and delta-by-recipe.png."""
import json
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
here=Path(__file__).resolve().parent; src=here.parent/'quant-ladder-logprob/results'
s=json.load(open(here/'summary.json')); items=[x for x in json.load(open(src/'items.json')) if x['split']=='test']; ids=[x['id'] for x in items]
rng=np.random.default_rng(20261025); B=20000
def gguf(fmt):
    rows={r['id']:r for r in map(json.loads,open(src/f'confirm_{fmt}.jsonl'))}; rows=[rows[i] for i in ids]
    gold=np.array(['ABCD'.index(r['gold']) for r in rows]); sc=np.array([r['rotations'][0]['letter_logprobs'] for r in rows]); al=np.array([r['aligned_mean_logprobs'] for r in rows])
    return {'mean_logprob':(al.argmax(1)==gold)*1.0,'centred_single_order':((sc-sc.mean(0)).argmax(1)==gold)*1.0,'original_letters':(sc.argmax(1)==gold)*1.0}
def ci(x):
    d=rng.multinomial(len(x),np.ones(len(x))/len(x),size=B)@x/len(x)*100; return {'pp':float(x.mean()*100),'ci95':np.quantile(d,[.025,.975]).tolist()}
b=gguf('BF16'); q=gguf('Q4_K_M')
data={'Q4_K_M (imatrix GGUF)':{k:ci(q[k]-b[k]) for k in b}}
names={'rtn4a':'4-bit asymmetric RTN','rtn4':'4-bit symmetric RTN'}
for v,l in names.items(): data[l]=s['delta_vs_ref'][v]
json.dump(data,open(here/'figure_data.json','w'),indent=2)
scorers=[('original_letters','Original letters'),('centred_single_order','Letter-centred, one order'),('mean_logprob','4-rotation mean logprob')]
cols=['#4C78A8','#E8873A','#B03A48']; fig,ax=plt.subplots(figsize=(9,4.6),dpi=200)
for i,(k,lab) in enumerate(scorers):
    for j,(name,col) in enumerate(zip(data,cols)):
        d=data[name][k]; y=i*4-(j-1)*1.0
        ax.errorbar(d['pp'],y,xerr=[[d['pp']-d['ci95'][0]],[d['ci95'][1]-d['pp']]],fmt='o',color=col,capsize=3,label=name if i==0 else None)
        ax.text(d['ci95'][1]+0.8,y,f"{d['pp']:+.1f}",va='center',fontsize=8,color=col,bbox=dict(fc='white',ec='none',pad=0.8))
ax.axvline(0,color='#444',lw=.8); ax.axvline(-1,color='#999',lw=.8,ls='--')
ax.set_yticks([0,4,8]); ax.set_yticklabels([l for _,l in scorers]); ax.set_xlabel('4-bit minus bf16 accuracy, percentage points (95% CI)'); ax.set_xlim(-34,16)
ax.set_title('Same questions, same bf16 model: the sign depends on the scorer, the size on the recipe',fontsize=10,loc='left')
ax.legend(fontsize=8,loc='lower left',frameon=False); ax.spines[['top','right']].set_visible(False); fig.tight_layout(); fig.savefig(here/'delta-by-recipe.png')
print(json.dumps({k:{s_:round(v['pp'],2) for s_,v in d.items()} for k,d in data.items()},indent=1))
