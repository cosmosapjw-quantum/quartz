from paths99 import *
import multi98 as prev
from multiplan99 import LANES,ARMS,GAMES,key
from resident99 import verify
from data95 import lines
import collections as C,random,gzip,statistics,math,re,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
br=prev.br
NEW=RUN/'quartz_multigame_resident99'
OLD=prev.NEW
class MoSize(prev.MoEval):
 def __init__(self,size):
  self.size=size;self.lane='hex';self.e=prev.MoEval('hex5').e;self.nn=None;self.work='gtp_commands'
  self.e.gtp(f'boardsize {size}')
 def evaluate(self,g,s,h,legal,fen):
  self.e.gtp('clear_board');t=g.new_initial_state()
  for a in h:
   self.e.gtp('play '+('b' if t.current_player()==0 else 'w')+' '+t.action_to_string(a));t.apply_action(a)
  def dist(col):
   x=self.e.gtp('eval-twod '+col).split();assert len(x)%2==0
   assert all(re.fullmatch('[a-'+chr(96+self.size)+'][1-'+str(self.size)+']',k) for k in x[::2]),x
   z=[float(t) for t in x[1::2]];assert all(math.isfinite(t) for t in z)
   return min([t for t in z if t>=0],default=2*self.size+2.)
  b,w=dist('b'),dist('w');v=math.tanh((w-b)/3.)*(1 if s.current_player()==0 else -1)
  return dict(prior=[1./len(legal)]*len(legal),value=v),len(h)+3
class Quartz(prev.Quartz):
 def __init__(self,lane,binary=NEW):
  self.lane=lane;self.g=br.pyspiel.load_game(GAMES[key(lane)])
  if lane.endswith('mohex'):self.ev=MoSize(7 if lane.startswith('hex7') else 5)
  elif lane.startswith('go'):
   br.Gnu=prev.GnuReset;self.ev=br.Evaluator('go5')
   self.ev.e.gtp('boardsize '+('9' if lane=='go9' else '5'));self.ev.e.gtp('komi 0.5')
  else:self.ev=br.Evaluator('chess' if lane=='chess' else 'hex5')
  self.p=br.subprocess.Popen([str(binary)],stdin=br.subprocess.PIPE,stdout=br.subprocess.PIPE,text=True,bufsize=1)
def qa(q,h,j,a):
 cap,lock,proof,t=ARMS[a];return q.query(h,j['fen'],cap,lock,proof,False,j['seed'],t)
def inspect(g,h,j,r,a):
 s=br.replay(g,h,j['fen']);assert not s.is_terminal() and r['move'] in s.legal_actions()
 if r['route'] in ('WIN1','SOLE'):
  assert r['calls']==r['visits']==0
  if r['route']=='WIN1':assert s.child(r['move']).is_terminal() and s.child(r['move']).returns()[s.current_player()]==1
  else:assert len(s.legal_actions())==1
  return
 root=r['root'];assert root['root_n']==r['visits'] and root['evaluator_calls']<=r['visits']+1
 if a in ('B32','PL32'):assert r['calls']==root['evaluator_calls'] and r['move']==r['original']==root['best'];return
 if a=='FRESH':
  z=r.get('target98')
  if z:
   assert r['calls']==root['evaluator_calls']+z['extra'] and z['extra']==sum(x['calls'] for x in z['children'])<=6
   assert z['incumbent']==r['original'] and z['switched']==(z['values'][1]>z['values'][0])
   for m,v,c in zip((z['incumbent'],z['rival']),z['values'],z['children']):
    assert m==c['move'] and c['value']==v
    t=s.child(m)
    if c['terminal']:assert t.is_terminal() and v==t.returns()[s.current_player()]
    else:assert abs(v+sum(e['w'] for e in c['root']['edges'])/c['visits'])<1e-9
  return
 z=r['resident99'];mode={'RES_INC':1,'RES_POOL':2,'RES_GUARD':3,'BROAD4':4}[a]
 assert z['incumbent']==r['original'];verify(z,root,mode,[[-1.,1.],[-1.,1.]],r['move'],root['evaluator_calls'],r['calls'])
 if mode==4:assert r['move']==z['chosen']
def verify_root(q,j,rs):
 for a,r in rs.items():inspect(q.g,j['h'],j,r,a)
 b=rs['PL32']
 for a in ARMS:
  if a=='B32':continue
  r=rs[a];assert r['visits']==b['visits'] and r['original']==b['original']
  if 'root' in b:assert r['root']==b['root']
  else:assert r['move']==b['move'] and r['calls']==0
 if 'resident99' in rs['RES_POOL']:
  p,g=rs['RES_POOL'],rs['RES_GUARD'];assert p['move']==g['move']
  if not g['resident99']['skipped']:assert g['resident99']['after']==p['resident99']['after']
  else:assert g['calls']==b['calls']
def play(q,j,a,color,horizon):
 h=j['h'].copy();s=br.replay(q.g,h,j['fen']);rows=[]
 while not s.is_terminal() and len(rows)<horizon:
  arm=a if s.current_player()==color else 'B32';v=qa(q,h,j,arm);inspect(q.g,h,j,v,arm)
  rows.append(dict(arm=arm,player=s.current_player(),h=h.copy(),receipt=v));h.append(v['move']);s.apply_action(v['move'])
 terminal=s.is_terminal()
 if q.lane.startswith('go'):
  size=9 if q.lane=='go9' else 5;limit=240 if size==9 else 120
  if len(h)>=limit and h[-2:]!=[size*size]*2:terminal=False
 return dict(job=j,color=color,arm=a,history=h,terminal=terminal,returns=s.returns() if terminal else None,rows=rows)
def worker(lane):
 p=read(D/'MULTIPLAN99.json');fr=read(D/'MULTIFREEZE99.json')
 assert fr['plan']==sha(D/'MULTIPLAN99.json') and fr['source']==sha(Path(__file__)) and fr['new']==sha(NEW) and fr['old']==sha(OLD)
 for f,v in p['assets'].items():assert sha(f)==v
 scratch=RUN/('scratch_'+lane);scratch.mkdir(exist_ok=True);os.chdir(scratch)
 z=p['lanes'][lane];path=RUN/f'MULTI99_{lane}.jsonl.gz';assert not path.exists();ct=C.Counter()
 with Quartz(lane) as q,Quartz(lane,OLD) as old,gzip.open(path,'wt',compresslevel=3) as f:
  for j in z['jobs']:
   arms=list(ARMS);random.Random(j['seed']).shuffle(arms);rs={a:qa(q,j['h'],j,a) for a in arms};verify_root(q,j,rs)
   for a in ('B32','PL32','FRESH'):
    b=qa(old,j['h'],j,a);ct['calls']+=b['calls'];ct['old_checks']+=1
    assert all(rs[a][k]==b[k] for k in ('move','calls','visits','route','original')),(lane,j['id'],a)
   ct.update(roots=1,queries=len(arms),calls=sum(v['calls'] for v in rs.values()))
   f.write(json.dumps(dict(kind='root',job=j,arms=rs),separators=(',',':'),allow_nan=False)+'\n');f.flush()
  for i in z['game_ids']:
   j=z['jobs'][i];first=br.replay(q.g,j['h'],j['fen']).current_player()
   arms=[('B32',first)]+[(a,c) for a in ARMS if a!='B32' for c in (first,1-first)]
   random.Random(j['seed']+99).shuffle(arms)
   for a,c in arms:
    g=play(q,j,a,c,z['horizon']);ct.update(games=1,terminal=int(g['terminal']),calls=sum(r['receipt']['calls'] for r in g['rows']),moves=len(g['rows']))
    f.write(json.dumps(dict(kind='game',**g),separators=(',',':'),allow_nan=False)+'\n');f.flush()
   print('MULTI99_PROGRESS',lane,i,dict(ct),flush=True)
 print('MULTI99_DONE',lane,dict(ct),flush=True)
 return dict(lane=lane,file=path.name,sha256=sha(path),counts=dict(ct))
def main():
 if sys.argv[1]=='freeze':
  dump(D/'MULTIFREEZE99.json',dict(plan=sha(D/'MULTIPLAN99.json'),source=sha(Path(__file__)),new=sha(NEW),old=sha(OLD),audit=sha(D/'resident99.py'),prior_bridge=sha(prev.MG/'bridge.py')))
 else:
  # Each worker publishes separate lock only on actual completion, so failed lanes are resumable.
  with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as ex:
   fs=list(ex.map(worker,LANES))
  dump(D/'MULTILOCK99.json',dict(files=fs,freeze=sha(D/'MULTIFREEZE99.json')))
if __name__=='__main__':main()
