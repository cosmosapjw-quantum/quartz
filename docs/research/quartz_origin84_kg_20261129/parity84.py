from paths84 import D,P83,T,read,sha
from data83 import rows,raw
from action83 import snapshot,pool
from policy83 import score,choose_action
from readout84 import native
import math,time,json,collections
def main():
 m=read(P83/'MODEL83.json');cts=collections.Counter();err=0.;times=[0,0];records=[]
 for sp in ('TRAIN','CAL','TEST'):
  for r in rows(sp,P83):
   for name in ('G00','G01','G09','E00'):
    z=m['grammars'][name];spec=z['spec'];model=z['model']
    for stage in (0,1):
     pre=snapshot(r['prefix'],r['arms']['U8']['result'] if stage else None);base=r['arms']['C0']['decision'];s=r['seed']
     t=time.process_time_ns();a=choose_action(model,pre,base,s,stage,spec,.01);ref={str(k):score(model,pre,base,k,s,stage,spec,.01) for k in pool(pre,base['anchor'],spec['pool'])};times[0]+=time.process_time_ns()-t
     t=time.process_time_ns();b,sc=native(model,pre,base,s,stage,spec,.01);times[1]+=time.process_time_ns()-t
     assert a==b and set(ref)==set(sc),(a,b,ref,sc)
     e=max(abs(ref[k]-sc[k]) for k in sc);assert e<1e-10;err=max(err,e);cts['root_views']+=1;cts['action_scores']+=len(sc)
 for f in read(P83/'ARENA_LOCK.json')['files']:
  assert sha(P83/f['file'])==f['sha256']
  for ep in raw(P83/f['file']):
   g=ep['SELECT'];seed=g['seed']
   for r in g['rows']:
    if 'voc83' not in r:continue
    v=r['voc83'];c=v['decision'];z=m['grammars'][c['grammar83']];pre=snapshot(r['resident76']['prefix'],r if c['paid83'] else None)
    a,sc=native(z['model'],pre,c,seed,int(c['paid83']),z['spec'],.01)
    assert a==v['chosen'] and set(sc)==set(v['scores']);e=max(abs(sc[k]-v['scores'][k]) for k in sc);assert e<1e-10
    err=max(err,e);cts['arena_decisions']+=1;cts['action_scores']+=len(sc)
 # Same-state frozen/native old protocol parity for real evaluator and paths.
 from collect84 import load_eval,inputs,qsearch,b
 from bridge84 import TargetResident
 p=read(D/'PLAN84.json');doc,ref,joint=inputs()
 for seed in p['seeds']:
  ev=load_eval(seed)
  with TargetResident(ev,bin=T/'mcts_frozen83') as old,TargetResident(ev,bin=T/'mcts_demo') as new:
   for h in ([0,8,25,40],[16,24,32,40]):
    for name in ('C0','U8','M83_1'):
     a,ca,ma=qsearch(old,h,p['arms'],name,doc,ref,joint);b0,cb,mb=qsearch(new,h,p['arms'],name,doc,ref,joint)
     assert (ma,ca)==(mb,cb)
     for k in ('kind','cap','move','physical_nn','cache_receipt','votes','resident76','allocation65'):
      if k in a:
       # frontier wall timing in a native receipt is excluded.
       def clean(x):
        if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if k not in ('wall_ns','cpu_ns','whole_ns')}
        if isinstance(x,list):return [clean(y) for y in x]
        return x
       assert clean(a[k])==clean(b0[k]),(seed,h,name,k)
     cts['old_new_searches']+=1;cts['old_new_nn']+=a['actual_nn']+b0['actual_nn']
 z=dict(counts=dict(cts),max_score_abs_error=err,python_full_readout_ns=times[0],native_ffi_full_readout_ns=times[1],scope='Python feature extraction and FFI marshalling included; Python comparison computes choose and full scores; not production native hot-path benchmark')
 (D/'PARITY84.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n');print('PARITY',z,flush=True)
if __name__=='__main__':main()
