from paths99 import *
from resident99 import *
from collect98 import setup
from telescope97 import cont64
from data95 import lines
from intake97 import rap_cont
import gzip,collections as C,multiprocessing as mp,statistics
from concurrent.futures import ProcessPoolExecutor
def work(i):
 p=read(D/'PLAN99.json');_,m,rp,hm=setup();x=read(RUN/'RAP_LABELS99.json');ct=C.Counter();f=RUN/f'RAPDEV99_{i}.jsonl.gz';assert not f.exists()
 with old.safe.Server(RAP) as s,old.safe.Server(rp['binary']) as ref,gzip.open(f,'wt',compresslevel=3) as fw:
  def compare(h,j,b,a0=None,a1=None):
   z={str(k):rap_move(s,h,j,k) for k in (1,2,3,4)}
   for k,v in z.items():root_equal(v,b);ct['calls']+=v['calls']
   a=z['1']['receipt']['resident99'];b0=z['2']['receipt']['resident99'];g=z['3']['receipt']['resident99']
   assert a['rival']==b0['rival']==g['rival'] and a['incumbent']==b0['incumbent']==g['incumbent']
   assert a['after']==b0['after'] and a['old']==b0['old']
   assert z['2']['move']==z['3']['move'] and (g['extra']==0 if g['skipped'] else g['after']==b0['after'])
   ct['skips']+=int(g['skipped']);ct['pairs']+=1
   return z,a['incumbent'],a['rival']
  for r in x['rows'][i::2]:
   h=r['history'];j=r['job'];b=old.safe.search(ref,h,j,r['color'],'Q64');ct['calls']+=b['nn']
   z,a,c=compare(h,j,b);assert a==r['inc'] and c==r['rival']
   ct['old']+=1;fw.write(json.dumps(dict(kind='old',job=j,color=r['color'],history=h,labels=dict(dy=r['dy'],df=r['df']),prob=r['prob'],arms=z),separators=(',',':'))+'\n')
  # First actual eligible Q64 root per seat in new development families.
  for j in [v for v in p['rapfi'] if v['split']=='DEV'][i::2]:
   for color in j['color_order']:
    h=j['opening'].copy();screen=[]
    while len(h)<=p['rap_scan_max']:
     _,side,w=old.rf.e.replay(h,'freestyle')
     if w is not None:break
     b=old.safe.search(ref,h,j,color,'Q64');screen.append(b);ct['calls']+=b['nn']
     if side==color and b['nn']>0:
      a=rap_move(s,h,j,1,0);root_equal(a,b);ct['calls']+=a['calls']
      zz=a['receipt'].get('resident99')
      if zz and zz['rival'] is not None:
       z,a,c=compare(h,j,b)
       g0=cont64(s,h,a,j,color);g1=cont64(s,h,c,j,color);ct['calls']+=g0['nn']+g1['nn'];ct['continuations']+=2;ct['fresh']+=1
       fw.write(json.dumps(dict(kind='fresh',job=j,color=color,history=h,labels=dict(dy=g1['payoff']-g0['payoff'],df=g1['actor_nn']-g0['actor_nn']),prob=1.,arms=z,cont0=g0,cont1=g1,screen=screen),separators=(',',':'))+'\n');break
     h.append(b['move'])
    else:pass
    ct['episodes']+=1
   fw.flush()
 print('DEV99',i,dict(ct),flush=True);return dict(file=f.name,sha256=sha(f),counts=dict(ct))
def main():
 assert sha(RUN/'RAP_LABELS99.json')==read(D/'INTAKE99.json')['rap']
 with ProcessPoolExecutor(max_workers=2,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(work,(0,1)))
 ct=C.Counter()
 for f in fs:ct.update(f['counts'])
 assert ct['old']==105
 dump(D/'DEV99_LOCK.json',dict(files=fs,counts=dict(ct),binary=sha(RAP),source=sha(Path(__file__))))
 print('DEV99_COMPLETE',dict(ct),flush=True)
if __name__=='__main__':main()
