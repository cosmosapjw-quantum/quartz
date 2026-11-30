from paths99 import *
from arena99 import check,rap_arm
from resident99 import *
from data95 import lines
import random,statistics as S,collections as C
def main():
 p,m,rp,hm,mods96,mods,learn,fr=check();l=read(D/'ARENA_LOCK99.json');jobs={}
 for f in l['files']:
  if f['lane']!='RAPFI':continue
  path=D/'evidence'/f['file'];assert sha(path)==f['sha256']
  for g in lines(path):
   if g['arm']!='RES_GUARD':continue
   j=g['job']
   for r in g['rows']:
    z=r['receipt'].get('resident99')
    if r['side']==g['color'] and z and not z.get('inactive'):
     jobs.setdefault(j['id'],dict(job=j,history=r['history']));break
 assert 0<len(jobs)<=16
 print('TIMING_ELIGIBLE_FAMILIES',len(jobs),'of16',flush=True)
 order=['Q64','TARGET_ALWAYS','RES_INC','RES_POOL','RES_GUARD','BROAD4'];rng=random.Random(202611309909);rows=[];ct=C.Counter()
 dump(D/'TIMING_PLAN99.json',dict(jobs=list(jobs.values()),arms=order,reps=2,arena=sha(D/'ARENA_LOCK99.json'),scope='single worker randomized order, one active reached held-out root per eligible family; families without a paid root excluded; diagnostic, not independent family credit'))
 with old.safe.Server(RAP) as s:
  for j in jobs.values():
   for i in range(2):
    oo=order.copy();rng.shuffle(oo);v={}
    for a in oo:
     r=rap_arm(s,j['history'],j['job'],a,m,learn);v[a]={k:r[k] for k in ('move','calls','cpu_ns','wall_ns','visits')}
     v[a]['receipt']=r['receipt'];ct.update(queries=1,calls=r['calls'])
    assert v['RES_POOL']['move']==v['RES_GUARD']['move'] and v['RES_POOL']['calls']>=v['RES_GUARD']['calls']
    rows.append(dict(job=j,rep=i,order=oo,arms=v))
 from data95 import write_lines
 write_lines(RUN/'TIMING99.jsonl.gz',rows);out={}
 for a in order:
  out[a]={k:S.mean(r['arms'][a][k] for r in rows) for k in ('calls','cpu_ns','wall_ns')}
 dump(D/'TIMING99.json',dict(plan=sha(D/'TIMING_PLAN99.json'),raw=sha(RUN/'TIMING99.jsonl.gz'),counts=dict(ct),summary=out,scope='timing paired root, same exact board and evaluator, algorithms may choose different moves; no independent playing-strength evidence'))
 print('TIMING99',dict(ct),out,flush=True)
if __name__=='__main__':main()
