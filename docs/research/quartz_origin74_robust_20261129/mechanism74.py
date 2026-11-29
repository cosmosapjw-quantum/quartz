from plan74 import D,T,read,raw,sha
from collections import Counter
import json,sys
def sem(x):
 if isinstance(x,dict):return {k:sem(v) for k,v in x.items() if not k.endswith('_ns') and k not in ('played','schema','resident72','gvoc74')}
 if isinstance(x,list):return [sem(v) for v in x]
 return x
def prefix(r):
 if 'allocation65' not in r:return sem(r)
 s=r['allocation65'];z=r.get('resident72');inc=z['prefix']['incumbent'] if z else s['chosen']
 es=z['prefix']['edges'] if z else s['edges'];nn=z['prefix']['logical'] if z else r['nn'];phys=z['prefix']['physical'] if z else r['actual_nn']
 return dict(history=r['history'],partial=sem(r['partial']),inc=inc,edges=es,steps=s['steps'][:4],safe=s['safe'],nn=nn,phys=phys,keys=r['cache_receipt']['keys'][:nn])
def main(mode):
 lock=read(T/(mode+'_LOCK.json'));assert lock['plan']==sha(D/'PLAN.json') and lock['model']==sha(D/'MODEL.json')
 pairs=[('MIX','C0'),('MIX','GAUSS'),('MIX','STUDENT'),('MIX','MIX1'),('MIX','MIXPAIR'),('ABSTAIN','MIX'),('O73','C0'),('C0','MA4'),('GAUSS','C0'),('STUDENT','C0'),('MIX1','C0'),('MIXPAIR','C0'),('ABSTAIN','C0'),('MIX','O73')]
 out={}
 for arm,ref in pairs:
  c=Counter()
  for m in lock['files']:
   f=T/m['file'];assert sha(f)==m['sha256']
   for gs in raw(f):
    a,b=gs[arm],gs[ref];c['episodes']+=1;c['same_history']+=a['history']==b['history'];c['better']+=a['score2']>b['score2'];c['worse']+=a['score2']<b['score2'];c['delta_score2']+=a['score2']-b['score2'];c['delta_both_physical']+=a['actual_nn']-b['actual_nn']
    for r in a['rows']:
     if 'resident72' not in r:continue
     p=r['resident72']['prefix'];z=r['gvoc74'];op=r['resident72']['op'];dec=z['decision']
     c['resident']+=1;c['eligible']+=p['pair_ok'];c['fallback']+=dec['fallback'];c['buy']+=op!=0;c['one']+=op in (5,6);c['two']+=op in (7,8);c['physical']+=r['actual_nn']-p['physical'];c['switch']+=z['chosen']!=p['incumbent'];c['bought_no_action_change']+=bool(op) and z['chosen']==dec['chosen']
     if op:
      obs=z['observation'];c['low_reliability']+=obs.get('reliability',1.)<=.5;c['abstained']+=obs.get('abstained',False)
      m0=dict(p['targets'])[op if op<7 else op-2];c['cross_target_change']+=z['chosen']!=dec['chosen'] and z['chosen'] not in (m0,p['incumbent'])
    div=False
    for x,y in zip(a['rows'],b['rows']):
     assert x['history']==y['history']
     if x['arm']=='Q':
      assert prefix(x)==prefix(y),(arm,ref,x['history'])
      c['common_q_roots']+=1
      ex=x.get('resident72',{}).get('prefix',{});ey=y.get('resident72',{}).get('prefix',{})
      c['common_extra_physical_delta']+=x['actual_nn']-ex.get('physical',x['actual_nn'])-y['actual_nn']+ey.get('physical',y['actual_nn'])
      if ex and ey:c['common_op_disagreement']+=x['resident72']['op']!=y['resident72']['op']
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
