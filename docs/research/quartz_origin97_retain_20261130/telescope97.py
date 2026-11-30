"""Exact candidate-occupancy performance-difference audit, Q64 continuation."""
from paths97 import *
from arena97 import check
from data95 import lines
from intake97 import rap_cont
import live95 as old
import collections as C,gzip,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def cont64(s,h,a,j,color):
 hh=h+[a];rr=[]
 while True:
  _,side,w=old.rf.e.replay(hh,'freestyle')
  if w is not None:break
  r=old.safe.search(s,hh,j,color,'Q64');rr.append(r);hh.append(r['move'])
 z=dict(forced=a,history=hh,winner=w,payoff=color*w,rows=rr,nn=sum(r['nn'] for r in rr),actor_nn=sum(r['nn'] for r in rr if r['role']=='Q'))
 rap_cont(z,h,a,color);return z
def worker(i):
 p,mods96,mods,m,rp,hm,z=check();l=read(D/'ARENA_LOCK.json');f=next(f for f in l['files'] if f['lane']=='RAPFI' and f['shard']==i)
 path=D/'evidence'/f['file'];assert sha(path)==f['sha256'];idx={}
 for g in lines(path):
  if g['arm'] in ('Q64','H97'):idx[(g['job']['id'],g['color'],g['arm'])]=g
 ct=C.Counter();out=RUN/f'TELESCOPE_{i}.jsonl.gz';assert not out.exists()
 with old.safe.Server(rp['binary']) as s,gzip.open(out,'wt',compresslevel=3) as fw:
  for key,g in sorted(idx.items()):
   if key[2]!='H97':continue
   j=g['job'];color=g['color'];b=idx[key[:2]+('Q64',)];rr=[]
   for r in g['rows']:
    if r['side']!=color:continue
    h=r['history'];q=old.safe.search(s,h,j,color,'Q64');ct['calls']+=q['nn']
    a0=q['move'];a1=r['move'];dr=r['calls']-q['nn'];assert dr>=0
    buy=bool(r['probe'] and r['probe']['buy'])
    if not buy:assert a0==a1 and dr==0,(h,q,r)
    g0=g1=None;dy=df=0
    if a0!=a1:
     assert buy
     g0=cont64(s,h,a0,j,color);g1=cont64(s,h,a1,j,color)
     dy=g1['payoff']-g0['payoff'];df=g1['actor_nn']-g0['actor_nn']
     ct['calls']+=g0['nn']+g1['nn'];ct['continuations']+=2
    adv=500*dy-dr-df
    ct.update(roots=1,bought=int(buy),changed=int(a0!=a1),delta_y=dy,delta_root=dr,delta_future=df,adv_numerator=adv)
    if buy:ct['buy_positive']+=int(adv>0);ct['buy_negative']+=int(adv<0);ct['buy_zero']+=int(adv==0)
    if buy and a0==a1:ct['same_buy_root_cost']+=dr;ct['same_buys']+=1
    rr.append(dict(history=h,baseline=q,actual=dict(move=a1,calls=r['calls'],probe=r['probe']),buy=buy,changed=a0!=a1,dy=dy,dr=dr,df=df,adv_numerator=adv,cont0=g0,cont1=g1))
   yc=color*(g['winner']-b['winner']);dc=sum(r['calls'] for r in g['rows'] if r['side']==color)-sum(r['calls'] for r in b['rows'] if r['side']==color)
   total=500*yc-dc
   assert sum(r['adv_numerator'] for r in rr)==total,(key,total,sum(r['adv_numerator'] for r in rr))
   assert sum(r['dy'] for r in rr)==yc
   assert sum(r['dr']+r['df'] for r in rr)==dc
   ct['games']+=1;ct['game_net_numerator']+=total
   fw.write(json.dumps(dict(job=j,color=color,rows=rr,dy=yc,dc=dc,net_numerator=total),separators=(',',':'),allow_nan=False)+'\n');fw.flush()
 print('TELESCOPE',i,dict(ct),flush=True)
 return dict(file=out.name,sha256=sha(out),counts=dict(ct))
def main():
 with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,(0,1)))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['games']==32 and ct['bought']==98 and ct['adv_numerator']==ct['game_net_numerator']
 dump(D/'TELESCOPE97.json',dict(files=fs,counts=dict(ct),arena=sha(D/'ARENA_LOCK.json'),source=sha(Path(__file__)),scope='candidate H97 occupancy, actual Q64 continuation vs B128, exact signed payoff minus .002 calls, no time-cost identity; diagnostic reuse of arena, no independent weight credit'))
 print('TELESCOPE_TOTAL',dict(ct),flush=True)
if __name__=='__main__':main()
