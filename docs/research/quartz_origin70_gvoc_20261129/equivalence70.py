from plan70 import D,T,read,sha,raw
from collections import Counter
import json
out={}
for mode in ('MAIN','ARCHIVE','NOVEL','TRANSFER'):
 lock=read(T/(mode+'_LOCK.json'))
 assert lock['plan']==sha(D/'PLAN.json') and lock['model']==sha(D/'MODEL.json')
 c=Counter()
 for m in lock['files']:
  f=T/m['file']; assert sha(f)==m['sha256']
  for gs in raw(f):
   a,b=gs['FISH'],gs['NOBUY'];c['episodes']+=1
   assert a['history']==b['history'] and a['score2']==b['score2'] and a['actual_nn']==b['actual_nn']
   assert len(a['rows'])==len(b['rows'])
   for x,y in zip(a['rows'],b['rows']):
    assert x['history']==y['history'] and x['played']==y['played'] and x['actual_nn']==y['actual_nn']
    c['moves']+=1
    if 'resident70' in x:
     assert x['resident70']['op']==y['resident70']['op']==0
     assert x['gvoc70']['chosen']==y['gvoc70']['chosen']
     c['resident_roots']+=1
 out[mode]=dict(c)
assert sum(x['episodes'] for x in out.values())==552
z={'FISH_NOBUY_equivalence':out,'scope':'identical actual action history, outcome, physical NN and zero acquisition; not equal CPU time'}
(T/'EQUIVALENCE.json').write_text(json.dumps(z,indent=2,sort_keys=True)+'\n'); print(json.dumps(z,sort_keys=True))
