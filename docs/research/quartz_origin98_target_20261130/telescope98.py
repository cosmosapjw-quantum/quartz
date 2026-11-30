"""Exact Q64 continuation advantage of actual targeted switches on candidate occupancy."""
from paths98 import *
from arena98 import check,COMPILED
from telescope97 import cont64
from data95 import lines
import rap_compiled98 as rap,live95 as old
import collections as C,gzip,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
def worker(i):
 p,m,rp,hm,mods,mods96,rm,z=check();l=read(D/'ARENA_LOCK.json');f=next(f for f in l['files'] if f['lane']=='RAPFI' and f['shard']==i)
 path=D/'evidence'/f['file'];assert sha(path)==f['sha256'];idx={}
 for g in lines(path):
  if g['arm'] in ('Q64','TARGET_ALWAYS'):idx[(g['job']['id'],g['color'],g['arm'])]=g
 ct=C.Counter();out=RUN/f'TELESCOPE_{i}.jsonl.gz';assert not out.exists()
 with old.safe.Server(COMPILED) as s,gzip.open(out,'wt',compresslevel=3) as fw:
  for key,g in sorted(idx.items()):
   if key[2]!='TARGET_ALWAYS':continue
   j=g['job'];color=g['color'];b=idx[key[:2]+('Q64',)];rr=[]
   for r in g['rows']:
    if r['side']!=color:continue
    h=r['history'];q=old.safe.search(s,h,j,color,'Q64');ct['calls']+=q['nn'];rap.root_equal(r,q)
    a0=q['move'];a1=r['move'];dr=r['calls']-q['nn'];assert dr>=0
    z=r['receipt'].get('target98');buy=bool(z and z['buy'])
    if not buy:assert a0==a1 and dr==0
    else:assert dr==6
    g0=g1=None;dy=df=0
    if a0!=a1:
     assert buy;g0=cont64(s,h,a0,j,color);g1=cont64(s,h,a1,j,color)
     dy=g1['payoff']-g0['payoff'];df=g1['actor_nn']-g0['actor_nn'];ct['calls']+=g0['nn']+g1['nn'];ct['continuations']+=2
    adv=500*dy-dr-df
    ct.update(roots=1,bought=int(buy),changed=int(a0!=a1),delta_y=dy,delta_root=dr,delta_future=df,adv_numerator=adv)
    if buy:ct['positive']+=int(adv>0);ct['negative']+=int(adv<0);ct['zero']+=int(adv==0)
    if buy and a0==a1:ct['same_buys']+=1;ct['same_cost']+=dr
    rr.append(dict(history=h,baseline=q,actual=dict(move=a1,calls=r['calls'],target=z),buy=buy,changed=a0!=a1,dy=dy,dr=dr,df=df,adv_numerator=adv,cont0=g0,cont1=g1))
   yc=color*(g['winner']-b['winner']);dc=sum(r['calls'] for r in g['rows'] if r['side']==color)-sum(r['calls'] for r in b['rows'] if r['side']==color)
   total=500*yc-dc
   assert sum(r['adv_numerator'] for r in rr)==total and sum(r['dy'] for r in rr)==yc and sum(r['dr']+r['df'] for r in rr)==dc
   ct.update(games=1,game_net_numerator=total)
   fw.write(json.dumps(dict(job=j,color=color,rows=rr,dy=yc,dc=dc,net_numerator=total),separators=(',',':'),allow_nan=False)+'\n');fw.flush()
 print('TELESCOPE98',i,dict(ct),flush=True);return dict(file=out.name,sha256=sha(out),counts=dict(ct))
def main():
 with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,(0,1)))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['games']==32 and ct['bought']==183 and ct['changed']==50 and ct['adv_numerator']==ct['game_net_numerator']
 dump(D/'TELESCOPE98.json',dict(files=fs,counts=dict(ct),arena=sha(D/'ARENA_LOCK.json'),source=sha(Path(__file__)),scope='actual TARGET_ALWAYS occupancy, fixed Q64/B128 continuation; exact call-price identity, not CPU identity; diagnostic on same arena'))
 print('TELESCOPE98_TOTAL',dict(ct),flush=True)
if __name__=='__main__':main()
