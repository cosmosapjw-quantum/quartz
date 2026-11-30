from paths99 import *
import multi98 as old
import random
from itertools import product
LANES=('chess','go5','hex_rollout','hex_mohex','go9','hex7_rollout','hex7_mohex')
ARMS={'B32':(32,False,'none','none'),'PL32':(32,True,'generic','none'),'FRESH':(32,True,'generic','paired'),'RES_INC':(32,True,'generic','inc'),'RES_POOL':(32,True,'generic','pool'),'RES_GUARD':(32,True,'generic','guard'),'BROAD4':(32,True,'generic','broad')}
GAMES={**old.br.GAMES,'go9':'go(board_size=9,komi=0.5,max_game_length=240)','hex7':'hex(board_size=7,swap=False)'}
def key(l):return 'hex7' if l.startswith('hex7') else 'hex5' if l.startswith('hex') else l
def make():
 rng=random.Random(202611309902);p={};br=old.br
 prev=read(P98/'chess_repair/MULTI_PLAN98.json')
 base=read(old.MG/'evidence/generic/PLAN.json')
 for lane in LANES:
  if lane=='hex_mohex':p[lane]=p['hex_rollout'];continue
  if lane=='hex7_mohex':p[lane]=p['hex7_rollout'];continue
  k=key(lane);g=br.pyspiel.load_game(GAMES[k]);jobs=[];used=set()
  if lane in prev['lanes']:used.update((tuple(j['h']),j['fen']) for j in prev['lanes'][lane]['jobs'])
  if k in base['lanes']:used.update((tuple(j['h']),j['fen']) for j in base['lanes'][k]['jobs'])
  def add(h,fen=None):
   s=br.replay(g,h,fen);assert not s.is_terminal()
   z=(tuple(h),fen);assert z not in used;used.add(z)
   jobs.append(dict(id=len(jobs),h=h,fen=fen,seed=rng.randrange(2**63)))
  if lane=='chess':
   # Legal KQK starts, neither king adjacent nor black king attacked by white queen.
   def fen(w,b,q):
    z=[]
    for r in range(7,-1,-1):
     s='';n=0
     for f in range(8):
      c={(w):'K',(b):'k',(q):'Q'}.get((f,r))
      if c:
       if n:s+=str(n);n=0
       s+=c
      else:n+=1
     if n:s+=str(n)
     z.append(s)
    return '/'.join(z)+' w - - 0 1'
   def adjacent(a,b):return max(abs(a[0]-b[0]),abs(a[1]-b[1]))<=1
   while len(jobs)<6:
    w,b,q=rng.sample(list(product(range(8),repeat=2)),3)
    if adjacent(w,b) or q[0]==b[0] or q[1]==b[1] or abs(q[0]-b[0])==abs(q[1]-b[1]):continue
    f=fen(w,b,q)
    if ((),f) in used:continue
    try:
     s=br.replay(g,[],f)
     if s.is_terminal():continue
     for a in s.legal_actions():
      t=s.child(a)
      if not t.is_terminal():
       for a2 in t.legal_actions():t.child(a2).is_terminal()
    except RuntimeError:continue
    add([],f)
  else:
   sizes={'go5':[16,20,22,24,26,28],'hex5':[6,8,10,12,14,16],'go9':[28,36,44,52],'hex7':[16,22,28,34]}[k]
   for L in sizes:
    while True:
     h=old.random_history(g,rng,L,False)
     if (tuple(h),None) not in used:break
    add(h)
  ids=list(range(len(jobs))) if k in ('chess','go5','hex5') else [2,3]
  p[lane]=dict(jobs=jobs,game_ids=ids,horizon={'chess':48,'go5':60,'hex5':25,'go9':30,'hex7':49}[k])
 assets=prev['assets'];assert all(sha(f)==h for f,h in assets.items())
 dump(D/'MULTIPLAN99.json',dict(lanes=p,arms=ARMS,games=GAMES,assets=assets,source=sha(Path(__file__)),prices={l:.01 for l in LANES},scope='6 fresh families per existing lane; new-size Go9 and Hex7 4 roots and 2 game families each; same evaluator within each lane; prior call price retained for comparability, separately report CPU and native work; no cross-lane pooling, cutoff censored'))
 print('MULTIPLAN',[(l,len(v['jobs']),len(v['game_ids'])) for l,v in p.items()])
if __name__=='__main__':make()
