"""Post-hoc reference-depth diagnostic, never used for model selection.
For each fixed checkpoint, first two eligible TEST families in increasing ID
with >=2 distinct selected actions. Evaluate every selected action, paired
nested budgets 96/384. Selection uses action multiplicity, not payoff labels.
"""
from plan78 import D,T,read,sha
from fit78 import rows
from collect78 import load_eval,ref_action,setup
import collections,json,math,multiprocessing as mp,statistics
from concurrent.futures import ProcessPoolExecutor
def worker(seed):
 p=setup();xs=sorted((r for r in rows('TEST',D) if r['seed']==seed and len(r['reference'])>=2),key=lambda r:r['job']['id'])[:2]
 assert len(xs)==2
 ev=load_eval(seed);out=[]
 for r in xs:
  bd={a:(l,u) for a,l,u in r['prefix']['bounds']};refs={}
  for a,x in sorted(r['reference'].items(),key=lambda x:int(x[0])):
   y=ref_action(ev,r['history'],int(a),*bd[int(a)],[96,384])
   assert y['values'][0]==x['values'][1] and y['raw'][0]==x['raw'][1]
   if x['source']=='child_puct':assert y['trace'][0]==x['trace'][1]
   refs[a]=y
  out.append(dict(seed=seed,job=r['job'],history=r['history'],base=r['arms']['C0']['chosen'],references=refs,choices={a:x['chosen'] for a,x in r['arms'].items()}))
 assert ev.rows==sum(x['calls'] for r in out for x in r['references'].values())
 print('DEPTH',seed,'roots',len(out),'actions',sum(len(r['references']) for r in out),'NN',ev.rows,flush=True)
 return out
def main():
 p=read(D/'PLAN78.json')
 with ProcessPoolExecutor(max_workers=3,mp_context=mp.get_context('spawn')) as ex:rr=[r for group in ex.map(worker,p['seeds']) for r in group]
 signs=collections.Counter();n96=[];n384=[];g=[];dd=[]
 for r in rr:
  rv=r['references'];b=rv[str(r['base'])]['values']
  for a,x in rv.items():
   if x['source']=='child_puct':n96.append(x['trace'][0]['n']);n384.append(x['trace'][1]['n'])
   if int(a)==r['base']:continue
   d=[v-w for v,w in zip(x['values'],b)];sg=tuple(0 if abs(v)<1e-12 else (1 if v>0 else -1) for v in d);signs[str(sg)]+=1;dd.append(abs(d[0]-d[1]))
  g.append(max(x['values'][1]-b[1] for x in rv.values()))
 summary=dict(roots=len(rr),selected_actions=sum(len(r['references']) for r in rr),physical_nn=sum(x['calls'] for r in rr for x in r['references'].values()),leader_median_96=statistics.median(n96),leader_median_384=statistics.median(n384),unique_action_contrast_signs=dict(signs),mean_abs_contrast_change=statistics.fmean(dd),positive_deeper_oracle_roots=sum(x>1e-12 for x in g),mean_deeper_oracle_gain=statistics.fmean(g))
 out=dict(summary=summary,rows=rr,source_test_lock=sha(D/'TEST_LOCK.json'),model=sha(D/'MODEL78.json'),diagnostic_only=True)
 (D/'DEPTH78.json').write_text(json.dumps(out,indent=2,sort_keys=True)+'\n');print('DEPTH_DIAGNOSTIC',summary,flush=True)
if __name__=='__main__':main()
