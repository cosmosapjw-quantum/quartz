"""Bounded 1536 sensitivity diagnostic; no refit or policy selection.
Each split/checkpoint: first eligible multi-action root and first alternative
with weak leader support or cross-method sign disagreement at 384.
"""
from plan79 import D,T,read,sha
from fit79 import rows,target
from collect79 import setup,load_eval,pair
import collections,json,statistics,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def sign(x):return (x>1e-12)-(x<-1e-12)
def worker(args):
 split,seed=args;p=setup();xs=sorted((r for r in rows(split) if r['seed']==seed),key=lambda r:r['job']['id'])
 ev=load_eval(seed);out=None
 for r in xs:
  base=r['arms']['C0']['chosen'];vv=r['reference'][str(base)];v0=target(vv,1)
  for a,x in sorted(r['reference'].items(),key=lambda q:int(q[0])):
   if int(a)==base:continue
   d=[v-u for v,u in zip(target(x,1),v0)]
   support=[q['PUCT']['trace'][-1]['leader_n'] for q in (vv,x) if q['PUCT']['source']=='child_search']
   if not ((support and min(support)<8) or sign(d[0])!=sign(d[1])):continue
   bd={a0:(l,u) for a0,l,u in r['prefix']['bounds']};h=r['history'];refs={}
   for m in (base,int(a)):
    y=pair(ev,h,m,bd[m],[96,384,1536]);x0=r['reference'][str(m)]
    for mode in ('PUCT','BAL'):
     assert y[mode]['values'][:2]==x0[mode]['values'] and y[mode]['trace'][:2]==x0[mode]['trace']
    refs[str(m)]=y
   out=dict(split=split,seed=seed,job=r['job'],history=h,base=base,alternative=int(a),refs=refs)
   break
  if out:break
 assert ev.rows==(sum(x['calls'] for q in out['refs'].values() for x in q.values()) if out else 0)
 print('DEEP',split,seed,'found',bool(out),'NN',ev.rows,flush=True)
 return out
def main():
 p=setup();args=[(sp,s) for sp in ('TRAIN','CAL','TEST') for s in p['seeds']]
 with ProcessPoolExecutor(max_workers=6,mp_context=mp.get_context('spawn')) as ex:rr=list(ex.map(worker,args))
 data=[r for r in rr if r];ct=collections.Counter();changes=[]
 for r in data:
  a=r['refs'][str(r['alternative'])];b=r['refs'][str(r['base'])]
  d=[[v-u for v,u in zip(target(a,i),target(b,i))] for i in range(3)]
  r['contrasts']=d
  for mode,i in [('PUCT_leader',0),('BAL_max',1)]:
   ct[mode+'_384_1536_flip']+=sign(d[1][i])*sign(d[2][i])<0
   ct[mode+'_96_384_flip']+=sign(d[0][i])*sign(d[1][i])<0
   changes.append(abs(d[2][i]-d[1][i]))
  ct['cross_method_384_disagree']+=sign(d[1][0])!=sign(d[1][1]);ct['cross_method_1536_disagree']+=sign(d[2][0])!=sign(d[2][1])
  ct['physical_nn']+=sum(x['calls'] for q in r['refs'].values() for x in q.values())
 ct['matched_pairs']=len(data);ct['skipped']=len(rr)-len(data)
 o=dict(counts=dict(ct),mean_abs_deeper_contrast_change=statistics.fmean(changes) if changes else None,rows=data,plan=sha(D/'PLAN79.json'),source=sha(D/'depth79.py'),diagnostic_only=True)
 (D/'DEEP79.json').write_text(json.dumps(o,indent=2,sort_keys=True)+'\n');print('DEEP_RESULT',o['counts'],o['mean_abs_deeper_contrast_change'],flush=True)
if __name__=='__main__':main()
