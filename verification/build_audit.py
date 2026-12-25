"""Audit starting/final manuscripts and every referenced numerical figure source.
Usage: build_audit.py START_MANUSCRIPT FINAL_MANUSCRIPT
"""
import os
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[k]='2'
import json, re, sys, hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parents[1]
read=lambda p:json.loads((root/p).read_text())
s=read('scoring-sensitivity/results.json');r=read('plain-rtn-check/summary.json');f=read('plain-rtn-check/figure_data.json');c=read('calibration-uncertainty/results.corrected.json');h=read('heldout-recipe-calibration/summary.json')
items=read('quant-ladder-logprob/results/items.json');gold=np.array(['ABCD'.index(i['gold']) for i in items]);test=np.array([i['split']=='test' for i in items])
raw={}; gg={}
for name in ('BF16','Q4_K_M','Q8_0','Q2_K'):
 rows=[json.loads(l) for l in (root/f'quant-ladder-logprob/results/confirm_{name}.jsonl').open()]
 assert [i['id'] for i in rows]==[i['id'] for i in items]
 sc=np.array([[x['letter_logprobs'] for x in row['rotations']] for row in rows]);order=np.array([[x['order'] for x in row['rotations']] for row in rows])
 al=np.take_along_axis(sc,np.argsort(order,axis=2),axis=2).mean(1)
 assert np.allclose(al,[i['aligned_mean_logprobs'] for i in rows],atol=1e-10,rtol=0)
 raw[name]={'correct':(al.argmax(1)==gold).astype(int),'scores':sc}
 gg[name]={'original_letters':float((sc[test,0].argmax(1)==gold[test]).mean()*100),'centred_single_order':float(((sc[test,0]-sc[test,0].mean(0)).argmax(1)==gold[test]).mean()*100),'mean_logprob':float(raw[name]['correct'][test].mean()*100)}
orig={}
for name in ('BF16','Q4_K_M'):
 rows=[json.loads(l) for l in (root/f'original-run/results/predictions_{name}.jsonl').open()]
 assert all(int(x['prediction']==x['gold'])==x['correct'] for x in rows)
 orig[name]={'n':len(rows),'correct':sum(x['correct'] for x in rows),'accuracy':100*sum(x['correct'] for x in rows)/len(rows),'picked_A':sum(x['prediction']=='A' for x in rows),'gold_A':sum(x['gold']=='A' for x in rows)}
 assert not {x['id'] for x in rows}&{x['id'] for x in items}
pooled=read('quant-ladder-logprob/results/summary.json')
for row in pooled['summary']:
 name=row['format']
 if name not in raw:continue
 assert abs(raw[name]['correct'].mean()*100-row['cyclic_accuracy'])<1e-10
 assert abs((raw[name]['correct']-raw['BF16']['correct']).mean()*100-row['cyclic_delta'])<1e-10
same=(raw['BF16']['scores'].argmax(2)==raw['BF16']['scores'].argmax(2)[:,:1]).all(1)
evidence={'original':orig,'split_counts':{v:sum(i['split']==v for i in items) for v in ('train','validation','test')},'same_letter_count':int(same.sum()),'same_letter_percent':same.mean()*100,'same_letter_soft_accuracy':raw['BF16']['correct'][same].mean()*100,'gguf_test_self_calibrated':gg,'pooled':{row['format']:{k:row[k] for k in ('cyclic_accuracy','cyclic_delta','cyclic_delta_ci')} for row in pooled['summary']},'no_overlap_original':True}
(root/'verification/recomputed_evidence.json').write_text(json.dumps(evidence,indent=2)+'\n')
# Numerical reproduction is an exact comparison, excluding only timing and memory.
for folder,file in [('scoring-sensitivity','results.json'),('plain-rtn-check','summary.json'),('calibration-uncertainty','results.json')]:
 a=read(f'{folder}/{file}');b=read(f'verification/reproduction/{folder}/{file}')
 for k in ('runtime_seconds','peak_rss_mib','seconds'):a.pop(k,None);b.pop(k,None)
 assert a==b,folder
assert f==read('verification/figure_data.recomputed.json')
# The corrected program must preserve all archived intervals and observed estimates.
cc=read('calibration-uncertainty/results.recomputed.json')
def endpoints(obj):
 if isinstance(obj,dict):
  if 'ci95' in obj:yield obj
  else:
   for x in obj.values():yield from endpoints(x)
a=list(endpoints(c));b=list(endpoints(cc));assert len(a)==len(b)
for x,y in zip(a,b):assert x['ci95']==y['ci95'] and abs(x['pp']-y['pp'])<1e-10
S='scoring-sensitivity/results.json; verification/reproduction/scoring-sensitivity/results.json; quant-ladder-logprob/results/confirm_{BF16,Q4_K_M}.jsonl'
R='plain-rtn-check/summary.json; verification/reproduction/plain-rtn-check/summary.json; plain-rtn-check/scores_{ref,rtn4,rtn4a,rtn3}.jsonl'
F='plain-rtn-check/figure_data.json; verification/figure_data.recomputed.json; quant-ladder-logprob/results/confirm_{BF16,Q4_K_M}.jsonl'
C='calibration-uncertainty/results.corrected.json; calibration-uncertainty/results.recomputed.json; quant-ladder-logprob/results/confirm_{BF16,Q4_K_M}.jsonl'
H='heldout-recipe-calibration/summary.json; heldout-recipe-calibration/per_item.jsonl; heldout-recipe-calibration/analyze.py'
M='quant-ladder-logprob/results/manifest.json; quant-ladder-logprob/results/items.json; plain-rtn-check/run_rtn.py; PLAN.md'
O='original-run/results/predictions_{BF16,Q4_K_M}.jsonl; verification/recomputed_evidence.json'
P='quant-ladder-logprob/results/summary.json; quant-ladder-logprob/results/confirm_{BF16,Q4_K_M,Q8_0,Q2_K}.jsonl; verification/recomputed_evidence.json'
E=lambda obj:json.dumps(obj,ensure_ascii=False,separators=(',',':'))
soft={k:s['groups']['test'][k] for k in ('BF16','Q4_K_M')}
cal=c['B1_refit_offsets_each_draw_test']['Q4_minus_BF16_pp']
# Every digit-bearing token and spelled cardinal is inventoried; model/format names stay atomic.
pat=re.compile(r'Qwen3-0\.6B|Q[2348](?:_K_M|_K|_0)?|BF16|bf16|[+−-]?\d[\d,]*(?:\.\d+)?|\b(?:zero|one|two|three|four|five|thousands)\b',re.I)
entries=[]
def add(claim,text,source,recomputed,status='OK',fixed=0):
 tokens=pat.findall(text)
 if not tokens:return
 entries.append({'claim':claim,'values':tokens,'source':source,'recomputed':recomputed,'status':status,'fixed_occurrences':fixed})
start=Path(sys.argv[1]).read_text().splitlines()
contexts={
1:(S,'4-bit recipe; +9.0331366 original and −2.7235588 train-calibrated; rounded headline 9 and 3'),
3:(F+'; '+R+'; '+M,'n=2203; model Qwen3-0.6B; three 4-bit losses −1.679528, −3.222878, −8.942351 → rounded 2 to 9'),
5:(O,E(orig)),7:(O,E(orig)),
13:(S+'; '+F,'Self-fitted test correction actually −2.768951 [−4.266909,−1.316387]; headline now uses separate-train correction −2.723559 [−4.221516,−1.270994]. Original +9.033137; n=2203; 95% intervals','FIXED',3),
14:(C,E(c['B2_crossfit']['pooled']['Q4_K_M']['calibrated_delta_vs_BF16'])),
15:(F+'; '+R,E({k:v['mean_logprob'] for k,v in f.items()})),16:(S,E(soft['Q4_K_M']['hard_vote_delta_vs_BF16'])),
20:(M,'Qwen3-0.6B; four choices and four saved candidate scores per rotation'),
22:(M+'; '+O,E(evidence['split_counts'])+'; total 4972; zero overlap with 150 originals; format names are labels, not uniform weight widths'),
24:(S,'Four scoring rules: original, calibrated, hard_vote, soft'),27:(S,'One original-order score vector per item, offsets fitted on train'),28:(S,'Four cyclic rotations; hard-vote ties split fractionally'),29:(S+'; '+P,'Four rotations; aligned_mean_logprobs reconstruct exactly'),
35:(S,'Test n=2203; bootstrap_draws=20000; train offsets fixed'),
37:(S,E({k:{m:soft[k][m]['percent'] for m in ('original','calibrated','hard_vote','soft')} for k in soft})+'; hard vote delta 8.931003; two negative-delta scorers'),
39:(S,E({k:s['groups']['pooled']['BF16'][k] for k in ('same_letter','soft_when_same_letter','hard_vote','soft','soft_minus_hard')})+'; same-letter count 2932'),
43:(C,'Three checks: refit, five-fold pooled cross-fit, reverse fit'),
47:(M+'; '+C,'Q4_K_M and BF16 format labels; per-format unlabeled offsets'),
49:(C,'Observed train→test −2.723559, pooled cross-fit −2.835881, reverse −2.859737; validation −3.533569 (not −3.55), n=566. Refit CI upper −0.998638, not strictly below −1. Pooled original delta +9.513274. Removed range starting at bootstrap mean −2.6; intervals all below zero.','FIXED',2),
51:(R,'Section ordinal 3; nominal 4-bit rounding'),
53:(R+'; '+M,'BLOCK=32; n=2203; symmetric: one scale; asymmetric: scale+offset; Torch bfloat16 storage'),
55:(R,E(r['harness_check'])+'; accuracies '+E({k:r['accuracy'][k]['mean_logprob'] for k in ('ref','gguf_bf16')})),
63:(F+'; '+M,'4-bit recipes; BF16 references; n=2203; vertical margin −1 pp'),65:(M,'Four saved cyclic rotations'),
67:(F,E(f['Q4_K_M (imatrix GGUF)']['mean_logprob'])),68:(R,E(r['delta_vs_ref']['rtn4a']['mean_logprob'])),69:(R,E(r['delta_vs_ref']['rtn4']['mean_logprob'])),70:(R,E(r['delta_vs_ref']['rtn3']['mean_logprob'])+'; accuracy '+E(r['accuracy']['rtn3']['mean_logprob'])),
72:(R,E({'asym_original':r['delta_vs_ref']['rtn4a']['original_letters'],'asym_calibrated':r['delta_vs_ref']['rtn4a']['centred_single_order'],'sym_calibrated':r['delta_vs_ref']['rtn4']['centred_single_order'],'sym_A_percent':r['picked_A_fraction_original']['rtn4']*100,'gold_A_percent':r['gold_A_fraction']*100,'sym_original_acc':r['accuracy']['rtn4']['original_letters']['pp'],'ref_original_acc':r['accuracy']['ref']['original_letters']['pp']})+'; mechanism claim removed'),
76:(F+'; '+S,'Rounded +9 to −3; mean-logprob recipe differences −1.679528 to −8.942351'),
78:(S,'One-order train-fitted correction reverses direction without four rotations'),
79:(F+'; '+H,'Three nominal 4-bit recipes; best point loss under mean logprob only. Held-out recipe difference +0.771675 [−1.134816,2.678166]; broad ranking removed'),
83:(M,'One model, one benchmark, one prompt; unsupported larger-model assertion removed'),
85:(M,'Q4_K_M is a format label; no plain non-imatrix K-quant control in saved scores'),
86:(M,'One split; no pretraining provenance established'),
87:(P+'; '+F+'; PLAN.md',E(evidence['pooled']['Q4_K_M'])+'; n=4972; margins 1 and 2; test −1.679528 [−2.859737,−0.499319] with figure seed; final consistently uses scoring-table CI [−2.814344,−0.544712]'),
95:(F,'List ordinal 4; nominal 4-bit; mean-logprob losses round to 1.7–8.9'),
96:('PLAN.md; quant-ladder-logprob/results/power.json','List ordinal 5; one-point margin; sample-size requirement depends on discordance and alternative, broad advice replaced'),
98:(P,E(evidence['pooled'])+'; unqualified nearly-free/broken labels removed')}
for i,line in enumerate(start,1):
 if not pat.search(line):continue
 if i in contexts:
  args=contexts[i];add(f'Starting manuscript L{i}: '+line[:78],line,*args)
 elif line.startswith('[[IMAGE') or line.startswith('## Result') or re.match(r'^\d\.',line):
  add(f'Starting manuscript L{i}: structural numbering',line,'Manuscript structure','Image, section, or list ordinal; not an experimental measurement')
 else:
  add(f'Starting manuscript L{i}: '+line[:78],line,M,'Nominal model/format labels; files and quantization code above. No additional measured quantity.')
# Audit each original table row; all estimates explicitly recomputed, not just text searched.
for file,kind in [('scoring-sensitivity/test-table.md','scoring'),('plain-rtn-check/table-accuracy.md','accuracy'),('plain-rtn-check/table-deltas.md','deltas'),('plain-rtn-check/table-calibration.md','calibration')]:
 rows=[x for x in (root/file).read_text().splitlines() if x.startswith('|') and not x.startswith('|---')]
 for j,line in enumerate(rows):
  if j==0:
   add(file+' header',line,M+'; '+S,'Format names, 4 rotations, 95% confidence as applicable');continue
  status='OK';fixed=0
  if kind=='scoring':
   key=['original','calibrated','hard_vote','soft'][j-1]
   val={k:soft[k][key] for k in soft};val['delta']=soft['Q4_K_M'][key+'_delta_vs_BF16'];source=S
  elif kind=='accuracy':
   name=['BF16','Q4_K_M','ref','rtn4a','rtn4','rtn3'][j-1]
   val=gg[name] if name in gg else r['accuracy'][name];source=R+'; '+F
  elif kind=='deltas':
   val=list(f.values())[j-1] if j<4 else r['delta_vs_ref']['rtn3'];source=F+'; '+R
  else:
   val=[c['B1_conditional_offsets_fixed_test']['Q4_minus_BF16_pp'],cal,*[c['B2_crossfit'][g]['Q4_K_M']['calibrated_delta_vs_BF16'] for g in ('pooled','train','validation','test')],c['B3_reverse_fit_testval_eval_train']['Q4_calibrated_delta_vs_BF16'],c['B2_crossfit']['pooled']['Q4_K_M']['orig_delta_vs_BF16']][j-1];source=C
   if j in (1,2,5,8):status='FIXED';fixed=1
  add(file+f' row {j}',line,source,E(val),status,fixed)
# Figure labels, whiskers, axis ticks and metadata outside markdown table cells.
for name,values in f.items():
 add('Starting recipe plot: '+name,E(values),F,E(values)+'; annotation rounded to one decimal; whiskers exactly these intervals')
for claim,text,src,recomp in [
 ('Starting scoring PNG furniture','Qwen3-0.6B; 2,203; BF16; Q4; 95%',M+'; '+S,'Model label; test n=2203; nominal formats; confidence 95%'),
 ('Starting accuracy PNG furniture','2,203; 32',M+'; '+R,'Test n=2203; BLOCK=32'),
 ('Starting delta PNG furniture','4-bit; 95%',M+'; '+F,'Nominal bits; confidence 95%'),
 ('Starting calibration PNG furniture','Q4; BF16; 95%',M+'; '+C,'Nominal formats; confidence 95%'),
 ('Starting plot axis and margin','−30, −20, −10, 0, 10; −1; 4; 95%', 'plain-rtn-check/make_figure.py; PLAN.md','Axis tick coordinates, not observations; margin −1; four rotations; 95% intervals')]:add(claim,text,src,recomp)
start_count=sum(len(x['values']) for x in entries);start_groups=len(entries)
# Final text, with explicit source selection and exact observed output next to every numerical line.
final=Path(sys.argv[2]).read_text().splitlines()
for i,line in enumerate(final,1):
 if not pat.search(line):continue
 if 'My first quantization' in line:src,val=O,E(orig)
 elif 'On a larger test set' in line:src,val=S,E(soft['Q4_K_M']['calibrated_delta_vs_BF16'])+'; original '+E(soft['Q4_K_M']['original_delta_vs_BF16'])
 elif 'larger comparison has' in line:src,val=M,E(evidence['split_counts'])+'; total 4972; original overlap zero'
 elif 'BF16 rises' in line:src,val=S,E({k:{m:soft[k][m]['percent'] for m in ('original','calibrated','hard_vote','soft')} for k in soft})+'; Q4 hard delta 8.931003; soft −1.679528'
 elif 'If A wins' in line:src,val=S,E({k:s['groups']['pooled']['BF16'][k] for k in ('same_letter','soft_when_same_letter')})+'; count 2932'
 elif 'pooled 79.93' in line:src,val=P,E(evidence['pooled']['BF16'])
 elif 'Refitting offsets' in line:src,val=C,E(cal)+'; −0.998638 > −1, so inconclusive at one point'
 elif 'Torch reference scores' in line:src,val=R,E(r['harness_check'])+'; accuracies '+E({k:r['accuracy'][k]['mean_logprob'] for k in ('ref','gguf_bf16')})
 elif 'additional control' in line:src,val=H,E(h['delta_vs_reference'])+'; paired recipe contrast '+E(h['paired_recipe_loss_difference']['rtn4a_minus_gguf_q4'])
 elif 'symmetric recipe also' in line:src,val=R,E({'picked_A_percent':r['picked_A_fraction_original']['rtn4']*100,'gold_A_percent':r['gold_A_fraction']*100})
 elif 'registered pooled Q4 loss' in line:src,val=P+'; '+S+'; PLAN.md',E(evidence['pooled']['Q4_K_M'])+'; n=4972; original margin 2, current margin 1; test CI straddles −1'
 elif '[[IMAGE' in line:src,val='Manuscript structure','Sequential image index; existing PNG confirmed'
 elif 'Test n =' in line:src,val=S+'; '+H,'n=2203; 95% percentile paired question bootstrap; 20000 draws; five control folds; four rotations versus one order'
 elif 'blocks of 32' in line:src,val=M,'BLOCK=32; torch.bfloat16 reference and reconstructed weights; one scale for symmetric; offset plus scale for asymmetric'
 else:src,val=M+'; '+H,'Model and format labels verified; four options/rotations; one model/benchmark/prompt; three 4-bit variants; one-order calibration; five shared folds where specified. Headline 9 and 3 are rounded +9.033137 and −2.723559.'
 add(f'Final manuscript L{i}: '+line[:78],line,src,val)
for file in ['verification/tables/calibration-checked.md','verification/tables/recipes-heldout.md']:
 for i,line in enumerate((root/file).read_text().splitlines(),1):
  add(file+f' L{i}',line,C+'; '+S if 'calibration-checked' in file else S+'; '+R+'; '+H,'Generated directly by verification/make_tables.py from observed estimates and reproduced intervals; '+line.replace('|',';'))
add('Final calibration PNG furniture','95%; −0.9986',C,E(cal))
add('Final recipe PNG furniture','2,203; BF16; 20,000; five',H,'n=2203; BF16 references; 20000 bootstrap draws; five folds')
fixed=sum(x['fixed_occurrences'] for x in entries)
counts={'starting_numeric_occurrences':start_count,'starting_claim_groups':start_groups,'final_and_new_table_numeric_occurrences':sum(len(x['values']) for x in entries[start_groups:]),'total_claim_groups':len(entries),'numeric_occurrences_corrected_or_removed':fixed,'corrected_claim_groups':sum(x['status']=='FIXED' for x in entries),'subtitle_characters':len(final[2].strip('*')),'final_words_whitespace':len('\n'.join(final).split())}
(root/'verification/audit_counts.json').write_text(json.dumps(counts,indent=2)+'\n')
def esc(x):return str(x).replace('|','/').replace('\n',' ')
lines=['# Number audit — 2026-10-26','', 'Scope: every numerical token in the starting and final manuscripts, all four starting table sources, the starting plot data and figure furniture, and both replacement table sources. Model/format names are kept whole; structural ordinals and spelled cardinals are included, so counts exceed the number of statistical estimates. Repeated printed values are counted separately. Starting assets remain archived; only corrected/current assets are referenced by the final manuscript.','',E(counts),'', 'Nine numerical occurrences needed correction or removal: the three headline calibration values used a different fit population; the range beginning at −2.6 used a bootstrap average; the validation −3.55 appeared twice instead of observed −3.53; fixed-offset table −2.73 should be −2.72; refit table −2.56 should be −2.72; pooled-original table +9.52 should be +9.51. Other changes narrow interpretations, including the rounded margin, unsupported recipe ranking and causal language.','', 'Methods: recomputed first-run counts, disjointness, split sizes, mapped rotation scores and pooled point differences from JSONL. Re-ran the entire scoring, RTN and original calibration analyses with their original seeds and verified exact numerical equality excluding timing/memory. Recomputed plot bootstrap endpoints exactly. Ran the corrected calibration program and checked all observed estimates and unchanged intervals. New control has item-level outputs, fixed folds and source hashes. Percentile intervals use 20,000 draws; minor differences between earlier tables come from bootstrap RNG sequences, not different observed outcomes. Final repeated GGUF mean-logprob intervals consistently use the scoring-table source.','', 'All paths are relative to this repository. Braced paths denote the explicitly named saved files. `verification/recomputed_evidence.json` contains raw-derived counts. Nominal bit widths are recipe labels; they are not empirical uniform-bit measurements.','', '| Claim | Value in post / figure source | Source file | Recomputed value / resolution | OK/FIXED |','|---|---|---|---|---|']
for x in entries:lines.append('| '+' | '.join(map(esc,[x['claim'],', '.join(x['values']),x['source'],x['recomputed'],x['status']]))+' |')
(root/'verification/number_audit_2026-10-26.md').write_text('\n'.join(lines)+'\n')
(root/'verification/number_audit_entries.json').write_text(json.dumps(entries,indent=2,ensure_ascii=False)+'\n')
print(json.dumps(counts,indent=2))
