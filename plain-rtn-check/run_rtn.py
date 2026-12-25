"""Score ARC-Easy test items with Qwen3-0.6B in bf16 with optional plain round-to-nearest weight quantization.

usage: run_rtn.py <variant: ref|rtn4|rtn3|rtn4a> <n_items> [--timing]
Writes scores_<variant>.jsonl (resumable). Same prompt and four cyclic rotations as the earlier study.
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='2'
os.environ['TOKENIZERS_PARALLELISM']='false'
import sys, json, time
from pathlib import Path
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
torch.set_num_threads(2)
variant, n = sys.argv[1], int(sys.argv[2]); timing='--timing' in sys.argv
here=Path(__file__).resolve().parent
items=[x for x in json.loads((here.parent/'quant-ladder-logprob/results/items.json').read_text()) if x['split']=='test'][:n]
tok=AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B')
model=AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-0.6B',torch_dtype=torch.bfloat16).eval()
BLOCK=32
def rtn(w,bits):
    """symmetric round-to-nearest, one scale per 32 weights along the input dimension"""
    shape=w.shape; x=w.float().reshape(-1,BLOCK); qmax=2**(bits-1)-1
    scale=x.abs().amax(1,keepdim=True)/qmax; scale[scale==0]=1
    q=torch.clamp(torch.round(x/scale),-qmax-1,qmax)
    return (q*scale).reshape(shape).to(torch.bfloat16)
def rtn_asym(w,bits):
    """asymmetric (min/max) round-to-nearest, scale and zero point per 32 weights"""
    shape=w.shape; x=w.float().reshape(-1,BLOCK); levels=2**bits-1
    lo=x.amin(1,keepdim=True); hi=x.amax(1,keepdim=True); scale=(hi-lo)/levels; scale[scale==0]=1
    q=torch.clamp(torch.round((x-lo)/scale),0,levels)
    return (q*scale+lo).reshape(shape).to(torch.bfloat16)
if variant!='ref':
    asym=variant.endswith('a'); bits=int(variant[3]); cnt=0
    with torch.no_grad():
        for layer in model.model.layers:
            for m in layer.modules():
                if isinstance(m,torch.nn.Linear): m.weight.copy_((rtn_asym if asym else rtn)(m.weight,bits)); cnt+=1
    print('quantized linear layers:',cnt,'bits',bits,flush=True)
L='ABCD'; lids=[tok.encode(c,add_special_tokens=False)[0] for c in L]
def prompt(x,order):
    body='Answer the multiple-choice science question. Reply with only the letter A, B, C, or D.\n\n'+x['question']+'\n'+'\n'.join(f'{c}. {x["choices"][j]}' for c,j in zip(L,order))
    return '<|im_start|>user\n'+body+'<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
out=here/f'scores_{variant}.jsonl'
done=set()
if out.exists() and not timing:
    for line in out.read_text().splitlines():
        try: done.add(json.loads(line)['id'])
        except Exception: break
t0=time.time(); k=0
with (open(os.devnull,'w') if timing else out.open('a',buffering=1)) as f:
    for x in items:
        if x['id'] in done: continue
        rots=[]
        for shift in range(4):
            order=[(j+shift)%4 for j in range(4)]
            ids=torch.tensor([tok.encode(prompt(x,order),add_special_tokens=False)])
            with torch.no_grad(): lg=model(ids,logits_to_keep=1).logits[0,-1].float()
            lp=torch.log_softmax(lg,-1)[lids]  # log prob over full vocab, like the earlier letter scores
            rots.append(dict(order=order,letter_logprobs=lp.tolist()))
        f.write(json.dumps(dict(id=x['id'],gold=x['gold'],rotations=rots))+'\n'); k+=1
        if timing and k>=3: break
print('items',k,'sec/item',(time.time()-t0)/max(k,1),flush=True)
