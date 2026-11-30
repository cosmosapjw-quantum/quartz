"""Actual native callback tests on old development roots only."""
from paths95 import *
from live95 import *
from fit95 import getdata,offline
from collections import Counter
def main():
 p,m,rp=load();data=getdata();checks=[];ct=Counter()
 # One representative for every observed model/target plus extra discordant
 # roots; never inspect the new arena opening panel to tune.
 for seed in sorted(map(int,p['models'])):
  selected={}
  for r in data:
   if r['seed']!=seed:continue
   z=offline(m['nn'],r);selected.setdefault(z['k'],(r,z))
  assert selected
  ev=load_eval(seed);ctx=nn_setup()
  with SequentialResident(ev,bin=NATIVE) as s:
   for k,(r,z) in sorted(selected.items()):
    h=r['history'];a=nn_move(s,h,'OPTIONS',seed,ctx,m);b=nn_move(s,h,'OPTIONS',seed,ctx,m)
    assert a['trace'] and a['move']==b['move']==z['a'] and a['cap']==b['cap']==z['k']
    assert a['calls']==b['calls']==r['stages'][str(k)]['physical']
    assert a['trace']==b['trace']
    checks.append(dict(seed=seed,history=h,k=k,move=a['move'],calls=a['calls'],trace=a['trace']))
    ct['nn_root_queries']+=2;ct['nn_calls']+=a['calls']+b['calls']
   assert ev.rows==s.checked==sum(2*x['calls'] for x in checks if x['seed']==seed)
 rchecks=[]
 with safe.Server(rp['binary']) as s:
  for j in rp['jobs'][:3]:
   h=j['opening'];a=rap_move(s,h,j,'OPTIONS',m);b=rap_move(s,h,j,'OPTIONS',m)
   assert (a['move'],a['calls'],a['visits'],a['route'])==(b['move'],b['calls'],b['visits'],b['route'])
   if a['probe'] is not None:
    assert a['probe']['buy']==rap_gate(m['rapfi'],a['probe']['prefix'])
    if not a['probe']['buy']:
     q=rap_move(s,h,j,'Q64',m);assert (a['move'],a['calls'],a['visits'])==(q['move'],q['calls'],q['visits']);ct['rapfi_queries']+=1;ct['rapfi_calls']+=q['calls']
   rchecks.append(dict(id=j['id'],move=a['move'],calls=a['calls'],route=a['route'],buy=a['probe']['buy'] if a['probe'] else None))
   ct['rapfi_queries']+=2;ct['rapfi_calls']+=a['calls']+b['calls']
 # Explicit candidate memory and no-future checks on all reached callback traces.
 for x in checks:
  ts=x['trace'];assert ts[0]['k']==0 and all(t['target']==x['k'] for t in ts)
  for i,t in enumerate(ts):assert t['move'] in t['pool'] and t['go']==(i<len(ts)-1)
 z=dict(checks=checks,rapfi=rchecks,counts=dict(ct),model=sha(D/'MODEL95.json'),source=sha(Path(__file__)))
 dump(D/'LIVE_TEST95.json',z);print('LIVE_TEST_OK',dict(ct),'targets',Counter(x['k'] for x in checks),rchecks,flush=True)
if __name__=='__main__':main()
