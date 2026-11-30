from paths100 import *
import multi98 as old
from multiplan99 import GAMES,key
from itertools import product
import random
LANES=('chess','go5','hex_rollout','hex_mohex','go9','hex7_rollout','hex7_mohex')
ARMS=['PL32','GUARD99','D50','D100','BROAD4']
def make():
 rng=random.Random(2026120110002);br=old.br;p={}
 pp=[read(P99/'MULTIPLAN99.json'),read(D.parent/'quartz_origin98_target_20261130/chess_repair/MULTI_PLAN98.json'),read(old.MG/'evidence/generic/PLAN.json')]
 for lane in LANES:
  if lane=='hex_mohex':p[lane]=p['hex_rollout'];continue
  if lane=='hex7_mohex':p[lane]=p['hex7_rollout'];continue
  k=key(lane);g=br.pyspiel.load_game(GAMES[k]);used=set();jobs=[]
  for prev in pp:
   for ll in (lane,k):
    if ll in prev['lanes']:used.update((tuple(j['h']),j['fen']) for j in prev['lanes'][ll]['jobs'])
  def add(h,fen=None):
   s=br.replay(g,h,fen);assert not s.is_terminal()
   z=(tuple(h),fen);assert z not in used;used.add(z)
   jobs.append(dict(id=len(jobs),h=h,fen=fen,seed=rng.randrange(2**63)))
  if lane=='chess':
   def fen(w,b,q):
    z=[]
    for r in range(7,-1,-1):
     s='';n=0
     for f in range(8):
      c={w:'K',b:'k',q:'Q'}.get((f,r))
      if c:
       if n:s+=str(n);n=0
       s+=c
      else:n+=1
     if n:s+=str(n)
     z.append(s)
    return '/'.join(z)+' w - - 0 1'
   while len(jobs)<4:
    w,b,q=rng.sample(list(product(range(8),repeat=2)),3)
    if max(abs(w[0]-b[0]),abs(w[1]-b[1]))<=1 or q[0]==b[0] or q[1]==b[1] or abs(q[0]-b[0])==abs(q[1]-b[1]):continue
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
   sizes={'go5':[16,20,24,28],'hex5':[6,10,14,18],'go9':[40,48,56,64],'hex7':[18,24,30,36]}[k]
   for L in sizes:
    while True:
     h=old.random_history(g,rng,L,False)
     if (tuple(h),None) not in used:break
    add(h)
  ids=list(range(4)) if k in ('chess','go5','hex5') else [2,3]
  p[lane]=dict(jobs=jobs,game_ids=ids,horizon={'chess':96,'go5':100,'hex5':25,'go9':160,'hex7':49}[k])
 assets=pp[1]['assets'];assert all(sha(f)==h for f,h in assets.items())
 write(D/'MULTIPLAN100.json',dict(lanes=p,arms=ARMS,games=GAMES,assets=assets,source=sha(Path(__file__)),prices={l:.01 for l in LANES},seed=2026120110002,
  scope='fresh families; paired roles; same evaluator perlane; GNU reset-only repair both arms; Hex evaluator twins share families and are not pooled; cutoff outcomes censored'))
 print('MULTIPLAN100',[(l,len(x['jobs']),len(x['game_ids'])) for l,x in p.items()])
if __name__=='__main__':make()
