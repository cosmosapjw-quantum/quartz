from plan75 import D,T,read,raw,sha
from collections import Counter
import json,sys
def sem(x):
 if isinstance(x,dict):return {k:sem(v) for k,v in x.items() if not k.endswith('_ns') and k not in ('played','schema','resident75','gvoc75','typed75')}
 if isinstance(x,list):return [sem(v) for v in x]
 return x
def prefix(r):
 if 'allocation65' not in r:return sem(r)
 s=r['allocation65'];z=r.get('resident75');inc=z['prefix']['incumbent'] if z else s['chosen']
 es=z['prefix']['edges'] if z else s['edges'];nn=z['prefix']['logical'] if z else r['nn'];phys=z['prefix']['physical'] if z else r['actual_nn']
 return dict(history=r['history'],partial=sem(r['partial']),inc=inc,edges=es,steps=s['steps'][:4],safe=s['safe'],nn=nn,phys=phys,keys=r['cache_receipt']['keys'][:nn])
def main(mode):
 lock=read(T/(mode+'_LOCK.json'));assert lock['plan']==sha(D/'PLAN.json') and lock['model']==sha(D/'MODEL.json')
 pairs=[('ADAPT','C0'),('FRONT','LEAF'),('FRONT','LEAF2'),('FRONT','CUT'),('HARD','FRONT'),('C0','MA4'),('LEAF','C0'),('LEAF2','C0'),('FRONT','C0'),('CUT','C0'),('HARD','C0'),('FRONT0','C0'),('ADAPT','FRONT')]
 out={}
 for arm,ref in pairs:
  c=Counter()
  for m in lock['files']:
   f=T/m['file'];assert sha(f)==m['sha256']
   for gs in raw(f):
    a,b=gs[arm],gs[ref];c['episodes']+=1;c['same_history']+=a['history']==b['history'];c['better']+=a['score2']>b['score2'];c['worse']+=a['score2']<b['score2'];c['delta_score2']+=a['score2']-b['score2'];c['delta_both_physical']+=a['actual_nn']-b['actual_nn']
    for r in a['rows']:
     if 'resident75' not in r:continue
     p=r['resident75']['prefix'];z=r['gvoc75'];op=r['resident75']['op'];dec=z['decision']
     c['resident']+=1;c['eligible']+=p['pair_ok'];c['fallback']+=dec['fallback'];c['buy']+=op!=0;c['one']+=1<=op<=3;c['two']+=4<=op<=6;c['front']+=7<=op<=9;c['extra_cpu_ns']+=r['extra_cpu_ns'] if op else 0;c['physical']+=r['actual_nn']-p['physical'];c['switch']+=z['chosen']!=p['incumbent'];c['bought_no_action_change']+=bool(op) and z['chosen']==dec['chosen']
     if op:
      obs=z['observation'];c['contractions']+=r['typed75']['before']!=r['typed75']['after'];c['terminal_visits']+=sum(v[2] for v in r['allocation65']['steps'][4:])
      if op>=7:c['frontier_nodes']+=r['typed75']['frontier']['nodes']
      m0=[p['incumbent'],*dict(p['targets']).values()][(op-1)%3];c['cross_target_change']+=z['chosen']!=dec['chosen'] and z['chosen'] not in (m0,p['incumbent'])
    div=False
    for x,y in zip(a['rows'],b['rows']):
     assert x['history']==y['history']
     if x['arm']=='Q':
      assert prefix(x)==prefix(y),(arm,ref,x['history'])
      c['common_q_roots']+=1
      ex=x.get('resident75',{}).get('prefix',{});ey=y.get('resident75',{}).get('prefix',{})
      c['common_extra_physical_delta']+=x['actual_nn']-ex.get('physical',x['actual_nn'])-y['actual_nn']+ey.get('physical',y['actual_nn'])
      if ex and ey:
       c['common_op_disagreement']+=x['resident75']['op']!=y['resident75']['op']
       if arm=='FRONT' and ref=='CUT':assert x['resident75']['op']==y['resident75']['op'] and sem(x['typed75'])==sem(y['typed75'])
     else:assert sem(x)==sem(y)
     c['common_roots']+=1;c['common_actual_physical_delta']+=x['actual_nn']-y['actual_nn']
     if x['played']!=y['played']:
      assert x['arm']=='Q';c['first_divergence']+=1;div=True;break
    if not div:assert a['history']==b['history'] and a['score2']==b['score2']
  assert c['episodes']==(336 if mode=='MAIN' else 72) and c['same_history']+c['first_divergence']==c['episodes'] and c['common_extra_physical_delta']==c['common_actual_physical_delta']
  out[arm+'-'+ref]=dict(c)
 z=dict(mode=mode,contrasts=out,lock_sha256=sha(T/(mode+'_LOCK.json')))
 (T/(mode+'_MECHANISM.json')).write_text(json.dumps(z,indent=2,sort_keys=True)+'\n')
 print(mode,json.dumps(z),flush=True)
if __name__=='__main__':main(sys.argv[1])
