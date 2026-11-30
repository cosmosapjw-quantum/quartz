"""Cross-domain targeted readout; use pinned existing OpenSpiel/Stockfish/GNU Go/MoHex."""
from paths98 import *
import sys,collections as C,random,gzip,statistics,math,time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
MG=D.parent/'quartz_multigame_decomp_20261130'
sys.path.insert(0,str(MG))
import bridge as br
from go_recheck import GnuReset
from mohex_recheck import MoEval,MOHEX
from run import random_history
from data95 import lines
OLD=RUN/'quartz_multigame_old98'
NEW=RUN/'quartz_multigame_target98'
LANES=('chess','go5','hex_rollout','hex_mohex')
ARMS={'B32':(32,False,'none','none'),'PL32':(32,True,'generic','none'),'T32':(32,True,'generic','paired'),'D32':(32,True,'generic','direct'),'PL40':(40,True,'generic','none')}
def gamekey(l):return 'hex5' if l.startswith('hex') else l
def evaluator(l):
 if l=='hex_mohex':return MoEval('hex5')
 br.Gnu=GnuReset
 return br.Evaluator(gamekey(l))
class Quartz(br.Quartz):
 def __init__(self,l,binary=NEW):
  self.lane=l;self.g=br.pyspiel.load_game(br.GAMES[gamekey(l)]);self.ev=evaluator(l)
  self.p=br.subprocess.Popen([str(binary)],stdin=br.subprocess.PIPE,stdout=br.subprocess.PIPE,text=True,bufsize=1)
 def query(self,h,fen,cap,lock=False,proof='none',post=False,seed=911,target='none'):
  root=br.replay(self.g,h,fen);assert not root.is_terminal()
  start=time.perf_counter_ns();cp=time.process_time_ns();rp=br.cpu(self.p);ep=br.cpu(self.ev.e.p) if self.ev.e else 0
  c=C.Counter();cache={};initial=br.initial(self.g,fen);first=initial.current_player()
  def state(hist):
   key=tuple(hist)
   if key not in cache:
    if not key:s=initial.clone()
    elif key[:-1] in cache:
     s=cache[key[:-1]][0].clone();assert not s.is_terminal() and key[-1] in s.legal_actions();s.apply_action(key[-1])
    else:s=br.replay(self.g,hist,fen)
    i=(first+len(key))%2;assert s.is_terminal() or s.current_player()==i
    cache[key]=(s,len(cache)+1,i)
   return cache[key]
  def send(v):
   self.p.stdin.write(json.dumps(v,separators=(',',':'),allow_nan=False)+'\n');self.p.stdin.flush()
  send(dict(cmd='search',h=h,n=self.g.num_distinct_actions(),cap=cap,lock=lock,proof=proof,post=post,seed=seed,target98=target))
  while True:
   line=self.p.stdout.readline()
   if not line:raise RuntimeError(f'Quartz EOF {self.p.poll()} lane={self.lane}')
   r=json.loads(line);typ=r['type']
   if typ=='result':break
   s,id,i=state(r['h'])
   if typ=='state':
    c['rule_requests']+=1;terminal=s.is_terminal()
    send(dict(id=id,player=1-2*i,legal=[] if terminal else s.legal_actions(),terminal=terminal,value=s.returns()[i] if terminal else 0.))
   elif typ=='eval':
    assert r['player']==1-2*i and r['legal']==s.legal_actions()
    c['evaluator_calls']+=1
    v,w=self.ev.evaluate(self.g,s,r['h'],r['legal'],fen);c['inner_work']+=w;send(v)
   else:raise RuntimeError(typ)
  assert r['move'] in root.legal_actions() and r['calls']==c['evaluator_calls']
  if r['route']=='WIN1':
   t=root.child(r['move']);assert t.is_terminal() and t.returns()[root.current_player()]==1
  if r['route']=='SOLE':assert len(root.legal_actions())==1
  r.update(wall_ns=time.perf_counter_ns()-start,python_cpu_ns=time.process_time_ns()-cp,rust_cpu_ns=br.cpu(self.p)-rp,external_cpu_ns=(br.cpu(self.ev.e.p)-ep if self.ev.e else 0),rule_requests=c['rule_requests'],inner_work=c['inner_work'],inner_work_unit=self.ev.work)
  return r
def plan():
 rng=random.Random(202611309899);p={}
 for lane in LANES:
  if lane=='hex_mohex':p[lane]=dict(p['hex_rollout']);continue
  g=br.pyspiel.load_game(br.GAMES[gamekey(lane)]);jobs=[];used=set()
  oldp=read(MG/'evidence/generic/PLAN.json') if (MG/'evidence/generic/PLAN.json').exists() else read(br.BASE/'quartz_multigame_run_20261130/PLAN.json')
  oldset={(tuple(j['h']),j['fen']) for j in oldp['lanes'][gamekey(lane)]['jobs']}
  def add(h,st,fen=None):
   s=br.replay(g,h,fen);assert not s.is_terminal();k=(tuple(h),fen);assert k not in used|oldset;used.add(k)
   jobs.append(dict(id=len(jobs),h=h,fen=fen,stratum=st,seed=rng.randrange(2**63)))
  sizes={'chess':(6,12,18,26),'go5':(6,12,18,22,26,28,30,32),'hex5':(4,6,8,10,12,14,16,18)}[gamekey(lane)]
  for L in sizes:
   while True:
    h=random_history(g,rng,L,False)
    if (tuple(h),None) not in used|oldset:break
   add(h,'random_legal')
  if lane=='chess':
   for fen in ['8/8/8/8/4k3/8/2Q5/4K3 w - - 0 1','8/8/8/3k4/8/4K3/4P3/8 w - - 0 1','8/8/8/5k2/8/3K4/2Q5/8 w - - 0 1','8/8/8/3k4/8/3K4/2P5/8 w - - 0 1']:
    add([],'endgame',fen)
   ids=[4,5,6]
  elif lane=='go5':ids=[3,5,7]
  else:ids=[2,4,6]
  p[lane]=dict(jobs=jobs,game_ids=ids,horizon={'chess':48,'go5':60,'hex5':25}[gamekey(lane)])
 z=dict(lanes=p,arms=ARMS,source=sha(Path(__file__)),old_binary=sha(OLD),asset_lock=sha(br.ASSET/'ASSETS.sha256'),assets={str(x):sha(x) for x in [br.ASSET/'unpacked/usr/games/stockfish',br.ASSET/'unpacked/usr/games/gnugo',MOHEX,*br.ASSET.glob('venv/lib/python3.12/site-packages/pyspiel*.so')]},scope='new engine-blind legal histories and endgames; Hex same states across separate evaluator lanes; 3 families/lane paired seats, right-censor explicit; exploratory',price_per_call=.01)
 dump(D/'MULTI_PLAN98.json',z);print('MULTI_PLAN',[(l,len(x['jobs']),x['game_ids']) for l,x in p.items()],flush=True)
def qarm(q,h,j,a):
 cap,lock,proof,target=ARMS[a]
 return q.query(h,j['fen'],cap,lock,proof,False,j['seed'],target)
def query_old(q,h,j,a):
 cap,lock,proof,target=ARMS[a]
 return q.query(h,j['fen'],cap,lock,proof,False,j['seed'])
def play(q,j,a,color,horizon):
 h=j['h'].copy();s=br.replay(q.g,h,j['fen']);rows=[]
 while not s.is_terminal() and len(rows)<horizon:
  arm=a if s.current_player()==color else 'B32';v=qarm(q,h,j,arm)
  rows.append(dict(arm=arm,player=s.current_player(),h=h.copy(),receipt=v));h.append(v['move']);s.apply_action(v['move'])
 terminal=s.is_terminal()
 if q.lane=='go5' and len(h)>=120 and h[-2:]!=[25,25]:terminal=False
 return dict(job=j,color=color,arm=a,history=h,terminal=terminal,returns=s.returns() if terminal else None,rows=rows)
def worker(lane):
 p=read(D/'MULTI_PLAN98.json');fr=read(D/'MULTI_FREEZE98.json')
 assert fr['plan']==sha(D/'MULTI_PLAN98.json') and fr['binary']==sha(NEW) and p['source']==sha(Path(__file__))
 for f,x in p['assets'].items():assert sha(f)==x
 z=p['lanes'][lane];path=RUN/f'MULTI_{lane}.jsonl.gz';assert not path.exists();ct=C.Counter()
 # old baseline from old native binary, with exactly the same evaluator initialization/reset
 # (bridge.BIN may have been rebuilt, but hash is pinned in plan).
 with Quartz(lane) as q,Quartz(lane,OLD) as old,gzip.open(path,'wt',compresslevel=3) as f:
  for j in z['jobs']:
   h=j['h'];arms=list(ARMS);random.Random(j['seed']).shuffle(arms);r={a:qarm(q,h,j,a) for a in arms}
   for a in ('B32','PL32','PL40'):
    b=query_old(old,h,j,a);ct['calls']+=b['calls'];ct['old_checks']+=1
    assert all(r[a][k]==b[k] for k in ('move','calls','visits','route','original')),(lane,j['id'],a,r[a]['move'],b['move'])
   for a in ('T32','D32'):
    v=r[a];b=r['PL32'];t=v.get('target98')
    assert v['visits']==b['visits'] and (v['calls']==b['calls'] if not t else v['calls']==b['calls']+t['extra'])
    if t:assert t['incumbent']==b['move']
    else:assert v['move']==b['move']
   ct['roots']+=1;ct['queries']+=5;ct['calls']+=sum(v['calls'] for v in r.values())
   f.write(json.dumps(dict(kind='root',job=j,arms=r),separators=(',',':'),allow_nan=False)+'\n');f.flush()
  for i in z['game_ids']:
   j=z['jobs'][i];first=br.replay(q.g,j['h'],j['fen']).current_player();arms=[('B32',first)]+[(a,c) for a in ARMS if a!='B32' for c in (first,1-first)]
   random.Random(j['seed']+98).shuffle(arms)
   for a,c in arms:
    g=play(q,j,a,c,z['horizon']);ct.update(games=1,terminal=int(g['terminal']),calls=sum(r['receipt']['calls'] for r in g['rows']),moves=len(g['rows']))
    f.write(json.dumps(dict(kind='game',**g),separators=(',',':'),allow_nan=False)+'\n');f.flush()
   print('MULTI_PROGRESS',lane,i,dict(ct),flush=True)
 print('MULTI_DONE',lane,dict(ct),flush=True)
 return dict(lane=lane,file=path.name,sha256=sha(path),counts=dict(ct))
def main():
 if sys.argv[1]=='plan':plan()
 elif sys.argv[1]=='freeze':
  p=read(D/'MULTI_PLAN98.json');assert p['source']==sha(Path(__file__)) and p['old_binary']==sha(OLD)
  dump(D/'MULTI_FREEZE98.json',dict(plan=sha(D/'MULTI_PLAN98.json'),binary=sha(NEW),rust=sha(ROOT/'src/bin/quartz_multigame_decomp.rs'),bridge=sha(MG/'bridge.py'),go_reset=sha(MG/'go_recheck.py'),mohex=sha(MG/'mohex_recheck.py')))
 else:
  with ProcessPoolExecutor(max_workers=4,mp_context=mp.get_context('spawn')) as ex:fs=list(ex.map(worker,LANES))
  dump(D/'MULTI_LOCK98.json',dict(files=fs,freeze=sha(D/'MULTI_FREEZE98.json'),source=sha(Path(__file__))))
if __name__=='__main__':main()
