"""Origin100: fixed same-evaluator multigame arena, resident readout, isolated logs.
Go reset v100r1 preserves historical seed order; only clear_board -> boardsize N.
No fresh-game execution until the published C06 launch record is present.
"""
from paths100 import *
import argparse,collections as C,gzip,math,random,re,subprocess,time,traceback
from concurrent.futures import ProcessPoolExecutor,as_completed
import multiprocessing as mp
MG=D.parent/'quartz_multigame_decomp_20261130'
sys.path.insert(0,str(MG))
import bridge as br
NEW=RUN/'quartz_multigame_resident100'
OLD=ROOT.parent/'quartz_origin99_resident_run_20261130/quartz_multigame_resident99'
PLAN=D/'MULTIPLAN100.json'
FREEZE=D/'MULTIFREEZE100.json'
ARMS=('B32','PL32','GUARD99','D50','D100','BROAD4')
GO_RESET='v100r1:clear_cache,set_random_seed1729,boardsizeN,replay,estimate_score'
def gamekey(lane):return 'hex7' if lane.startswith('hex7') else 'hex5' if lane.startswith('hex') else lane
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 tmp=p.with_name(p.name+'.tmp');write(tmp,x);tmp.replace(p)
def semantic(r):
 return {k:v for k,v in r.items() if not k.endswith('_ns')}
def stat(r,a):
 e=next((e for e in r['edges'] if e['move']==a),None)
 return [0,0.] if e is None else [e['n'],e['w']]
def close(x,y):return abs(x-y)<1e-9
class Engine(br.Engine):
 def __init__(self,path,args=(),log='engine'):
  self.path=Path(path);self.errpath=Path.cwd()/(log+'.stderr.log')
  self.err=open(self.errpath,'ab')
  self.p=subprocess.Popen([str(path),*args],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.err,text=True,bufsize=1)
 def close(self):
  try:super().close()
  finally:self.err.close()
class Fish(Engine):
 eval=br.Fish.eval
 def __init__(self,tag):
  super().__init__(br.ASSET/'unpacked/usr/games/stockfish',log=tag+'_stockfish')
  self.send('uci');self.ident=self.until(lambda l:l=='uciok')
  for s in ['setoption name Threads value 1','setoption name Hash value 8','setoption name UCI_Chess960 value false']:self.send(s)
  self.send('isready');self.until(lambda l:l=='readyok')
class GTP(Engine):
 gtp=br.Gnu.gtp
class GnuReset100(GTP):
 def __init__(self,size,tag):
  self.size=size
  super().__init__(br.ASSET/'unpacked/usr/games/gnugo',['--mode','gtp','--chinese-rules','--level','1','--seed','1729'],tag+'_gnugo')
  self.gtp('boardsize 5');self.gtp('komi 0.5')
  self.gtp(f'boardsize {size}');self.gtp('komi 0.5')
 def eval(self,g,h):
  self.gtp('clear_cache');self.gtp('set_random_seed 1729')
  # GNU Go clear_board leaves next_lunch accumulated; boardsize resets engine.
  self.gtp(f'boardsize {self.size}');s=g.new_initial_state()
  for a in h:
   x=s.action_to_string(a).split();assert len(x)==2
   self.gtp('play '+('black' if x[0].upper()=='B' else 'white')+' '+x[1]);s.apply_action(a)
  self.last_raw=self.gtp('estimate_score')
  m=re.match(r'([BW])\+([0-9.]+)',self.last_raw)
  if m:margin=float(m[2])*(1 if m[1]=='B' else -1)
  elif self.last_raw in ('0','Jigo','Draw'):margin=0.
  else:raise RuntimeError(self.last_raw)
  return math.tanh(margin/8.)*(1 if s.current_player()==0 else -1),len(h)+4
class MoHex(GTP):
 def __init__(self,size,tag):
  self.size=size
  super().__init__(br.ASSET/'mohex-build/src/mohex/mohex',log=tag+'_mohex')
  assert self.gtp('name')=='MoHex';self.gtp('boardsize 5');self.gtp(f'boardsize {size}')
 def eval(self,g,h):
  self.gtp('clear_board');s=g.new_initial_state()
  for a in h:
   self.gtp('play '+('b' if s.current_player()==0 else 'w')+' '+s.action_to_string(a));s.apply_action(a)
  def dist(color):
   x=self.gtp('eval-twod '+color).split();assert len(x)%2==0
   assert all(re.fullmatch('[a-'+chr(96+self.size)+'][1-'+str(self.size)+']',k) for k in x[::2]),x
   z=list(map(float,x[1::2]));assert all(math.isfinite(v) for v in z)
   return min([v for v in z if v>=0],default=2*self.size+2.)
  b,w=dist('b'),dist('w')
  return math.tanh((w-b)/3.)*(1 if s.current_player()==0 else -1),len(h)+3
class Evaluator(br.Evaluator):
 def __init__(self,lane,tag):
  self.lane=lane;self.nn=None;self.e=None;self.work='rollout_plies'
  if lane=='chess':self.e=Fish(tag);self.work='stockfish_reported_nodes'
  elif lane.startswith('go'):self.e=GnuReset100(9 if lane=='go9' else 5,tag);self.work='gtp_commands'
  elif lane.endswith('mohex'):self.e=MoHex(7 if lane.startswith('hex7') else 5,tag);self.work='gtp_commands'
 def evaluate(self,g,s,h,legal,fen):
  assert not s.is_terminal() and legal==s.legal_actions()
  if not self.e:
   # Historical four deterministic rollouts; byte-identical hash and RNG.
   rng=random.Random(int.from_bytes(hashlib.sha256(json.dumps(h,separators=(',',':')).encode()).digest()[:8],'big'))
   v=0.;w=0;i=s.current_player()
   for _ in range(4):
    t=s.clone()
    while not t.is_terminal():t.apply_action(rng.choice(t.legal_actions()));w+=1
    v+=t.returns()[i]/4
  elif self.lane=='chess':v,w=self.e.eval(s)
  else:v,w=self.e.eval(g,h)
  assert math.isfinite(v) and -1<=v<=1
  return dict(prior=[1./len(legal)]*len(legal),value=v),w
class Quartz:
 def __init__(self,lane,binary=NEW,tag='new'):
  self.lane=lane;self.g=br.pyspiel.load_game(read(PLAN)['games'][gamekey(lane)])
  self.ev=Evaluator(lane,tag);self.err=open(Path.cwd()/(tag+'_native.stderr.log'),'ab')
  self.p=subprocess.Popen([str(binary)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.err,text=True,bufsize=1)
 def close(self,failed=False):
  try:
   if self.p.poll() is None:
    if failed:self.p.terminate()
    else:self.p.stdin.write('{"cmd":"quit"}\n');self.p.stdin.flush()
    try:self.p.wait(timeout=5)
    except subprocess.TimeoutExpired:self.p.kill();self.p.wait(timeout=5)
  finally:self.err.close();self.ev.close()
 def __enter__(self):return self
 def __exit__(self,typ,*args):self.close(typ is not None)
 def query(self,h,j,a,audit=False):
  sroot=br.replay(self.g,h,j['fen']);assert not sroot.is_terminal()
  start=time.perf_counter_ns();cp=time.process_time_ns();rp=br.cpu(self.p);ep=br.cpu(self.ev.e.p) if self.ev.e else 0
  c=C.Counter();cache={};s0=br.initial(self.g,j['fen']);first=s0.current_player()
  def state(hist):
   key=tuple(hist)
   if key not in cache:
    if not key:s=s0.clone()
    elif key[:-1] in cache:
     s=cache[key[:-1]][0].clone();assert not s.is_terminal() and key[-1] in s.legal_actions();s.apply_action(key[-1])
    else:s=br.replay(self.g,hist,j['fen'])
    i=(first+len(key))%2;assert s.is_terminal() or s.current_player()==i
    cache[key]=(s,len(cache)+1,i)
   return cache[key]
  def send(v):
   self.p.stdin.write(json.dumps(v,separators=(',',':'),allow_nan=False)+'\n');self.p.stdin.flush()
  q=dict(cmd='search',h=h,n=self.g.num_distinct_actions(),cap=32,lock=a!='B32',proof='none' if a=='B32' else 'generic',post=False,seed=j['seed'],target98={'GUARD99':'guard','BROAD4':'broad'}.get(a,'none'))
  if a in ('D50','D100'):q['resident100']=dict(delta=.5 if a=='D50' else 1.,guard=True,audit=audit,mask=15,cell_deltas=None)
  send(q)
  while True:
   line=self.p.stdout.readline()
   if not line:raise RuntimeError(f'Native EOF rc={self.p.poll()} lane={self.lane}; see stderr')
   r=json.loads(line);typ=r['type']
   if typ=='result':break
   s,ident,i=state(r['h'])
   if typ=='state':
    c['rule_requests']+=1;terminal=s.is_terminal()
    send(dict(id=ident,player=1-2*i,legal=[] if terminal else s.legal_actions(),terminal=terminal,value=s.returns()[i] if terminal else 0.))
   elif typ=='eval':
    assert r['player']==1-2*i and r['legal']==s.legal_actions()
    c['evaluator_calls']+=1;v,w=self.ev.evaluate(self.g,s,r['h'],r['legal'],j['fen']);c['inner_work']+=w;send(v)
   else:raise RuntimeError(typ)
  assert r['move'] in sroot.legal_actions() and r['calls']==c['evaluator_calls']
  r.update(wall_ns=time.perf_counter_ns()-start,python_cpu_ns=time.process_time_ns()-cp,rust_cpu_ns=br.cpu(self.p)-rp,external_cpu_ns=br.cpu(self.ev.e.p)-ep if self.ev.e else 0,rule_requests=c['rule_requests'],inner_work=c['inner_work'],inner_work_unit=self.ev.work)
  inspect(self.g,h,j,r,a)
  return r
def compact_verify(z,root,r,delta):
 b,rv=z['incumbent'],z['rival'];assert b!=rv and b==r['original']
 assert z['delta']==delta and z['guard'] is True
 assert z['bounds']==[[-1.,1.],[-1.,1.]]
 old=[stat(root,b),stat(root,rv)];assert old==z['old']
 candidates=root['candidates'];assert z['ranks']==[next(i for i,v in enumerate(candidates) if v[0]==m) for m in (b,rv)]
 rival=max((x for x in candidates if x[0]!=b),key=lambda x:(stat(root,x[0])[0],x[1],-x[0]))[0]
 assert rv==rival
 intervals=[[(delta*w-2)/(delta*n+2),(delta*w+2)/(delta*n+2)] for n,w in old]
 assert all(close(v,w) for x,y in zip(intervals,z['intervals']) for v,w in zip(x,y))
 skip=intervals[0][0]-intervals[1][1]>1e-10;assert z['skipped']==skip
 assert z['root_n_before']==root['root_n'] and z['root_n_after']==root['root_n']+(0 if skip else 4)
 assert z['nn_before']==root['evaluator_calls'] and z['nn_after']==r['calls']==z['nn_before']+z['extra']
 assert len(z['block_calls'])==2 and all(0<=c<=2 for c in z['block_calls']) and z['extra']==sum(z['block_calls'])<=4
 for (n,w),(nn,ww) in zip(old,z['new']):
  assert nn==n+(0 if skip else 2) and abs(ww-w)<=(0 if skip else 2+1e-10)
 if skip:assert z['new']==old and z['values']==[] and z['extra']==0 and r['move']==b
 else:
  v=[max(-1.,min(1.,ww/nn if delta==1. else (delta*w+(ww-w))/(delta*n+2))) for (n,w),(nn,ww) in zip(old,z['new'])]
  assert all(close(x,y) for x,y in zip(v,z['values'])) and len(z['values'])==2
  assert r['move']==(rv if v[1]>v[0] else b)
 assert z['chosen']==r['move']
 if z['audit']:
  aft=z['after'];assert [stat(aft,m) for m in (b,rv)]==z['new']
  assert aft['root_n']==z['root_n_after'] and aft['evaluator_calls']==z['nn_after']
  for m,_ in candidates:
   if m not in (b,rv):assert stat(root,m)==stat(aft,m)
 else:assert 'after' not in z
def old_verify(z,root,r,mode):
 b,rv=z['incumbent'],z['rival'];assert b!=rv and b==r['original']
 assert z['mode']==mode and z['bounds']==[[-1.,1.],[-1.,1.]]
 old=[stat(root,b),stat(root,rv)];assert z['old']==old
 intervals=[[(w-2)/(n+2),(w+2)/(n+2)] for n,w in old]
 assert all(close(a,b) for x,y in zip(intervals,z['intervals']) for a,b in zip(x,y))
 skip=mode==3 and intervals[0][0]-intervals[1][1]>1e-10;assert z['skipped']==skip
 aft=z['after'];assert aft['candidates']==root['candidates']
 assert aft['root_n']==root['root_n']+(0 if skip else 4) and aft['evaluator_calls']==r['calls']==root['evaluator_calls']+z['extra']
 assert 0<=z['extra']<=4 and z['new']==[stat(aft,b),stat(aft,rv)] and r['move']==z['chosen']
 if skip:assert aft==root and not z['blocks'] and z['extra']==0 and z['chosen']==b
 elif mode==4:assert z['chosen']==aft['best'] and len(z['blocks'])==1
 else:
  for m,_ in root['candidates']:
   n,w=stat(root,m);nn,ww=stat(aft,m)
   if m in (b,rv):assert nn==n+2 and abs(ww-w)<=2+1e-10
   else:assert (n,w)==(nn,ww)
  v=[ww/nn for nn,ww in z['new']]
  assert all(close(x,y) for x,y in zip(v,z['values'])) and z['chosen']==(rv if v[1]>v[0] else b)
  assert [x['move'] for x in z['blocks']]==[b,rv] and all(x['visits']==2 for x in z['blocks'])
 if mode!=4:assert sum(x['calls'] for x in z['blocks'])==z['extra']
def inspect(g,h,j,r,a):
 s=br.replay(g,h,j['fen']);assert not s.is_terminal() and r['move'] in s.legal_actions()
 if r['route'] in ('WIN1','SOLE'):
  assert r['calls']==r['visits']==0 and a!='B32'
  if r['route']=='WIN1':assert s.child(r['move']).is_terminal() and s.child(r['move']).returns()[s.current_player()]==1
  else:assert len(s.legal_actions())==1
  return
 root=r['root'];assert root['root_n']==r['visits']<=32 and root['evaluator_calls']<=r['visits']+1
 assert r['original']==root['best']
 if a in ('B32','PL32'):assert r['calls']==root['evaluator_calls'] and r['move']==r['original'];return
 if a in ('GUARD99','BROAD4'):old_verify(r['resident99'],root,r,3 if a=='GUARD99' else 4)
 else:compact_verify(r['resident100'],root,r,.5 if a=='D50' else 1.)
def root_verify(q,j,rs):
 b=rs['PL32']
 for a in ARMS:
  inspect(q.g,j['h'],j,rs[a],a)
  if a=='B32':continue
  r=rs[a];assert r['visits']==b['visits'] and r['original']==b['original']
  assert r.get('root')==b.get('root')
 d,g=rs['D100'],rs['GUARD99'];assert all(d[k]==g[k] for k in ('move','calls','visits','route','original'))
 if 'resident100' in d:
  x,y=d['resident100'],g['resident99']
  for k in ('old','new','bounds','intervals','skipped','values','extra','chosen'):assert x[k]==y[k],(k,x[k],y[k])
def terminal_status(lane,s,h,n,horizon):
 if lane.startswith('go'):
  size=9 if lane=='go9' else 5;limit=240 if size==9 else 120
  if len(h)>=limit and h[-2:]!=[size*size]*2:return False,'synthetic_max_game_length'
 if s.is_terminal():return True,None
 assert n==horizon;return False,'new_ply_horizon'
def play(q,j,a,color,horizon):
 h=j['h'].copy();s=br.replay(q.g,h,j['fen']);rows=[]
 while not s.is_terminal() and len(rows)<horizon:
  arm=a if s.current_player()==color else 'B32';r=q.query(h,j,arm)
  rows.append(dict(arm=arm,player=s.current_player(),h=h.copy(),receipt=r))
  h.append(r['move']);s.apply_action(r['move'])
 terminal,censor=terminal_status(q.lane,s,h,len(rows),horizon)
 return dict(job=j,color=color,arm=a,history=h,terminal=terminal,censor=censor,returns=s.returns() if terminal else None,rows=rows)
def check_freeze():
 f=read(FREEZE)
 for path,h in f['files'].items():assert sha(path)==h,('freeze mismatch',path)
 return f
def freeze():
 p=read(PLAN);assert p['arms']==list(ARMS[1:])
 files=[PLAN,Path(__file__),D/'audit_multi100.py',D/'paths100.py',MG/'bridge.py',NEW,OLD,
 ROOT/'src/mcts/four_axis.rs',ROOT/'src/bin/quartz_multigame_decomp.rs']
 files+=list(map(Path,p['assets']))
 for path,h in p['assets'].items():assert sha(path)==h
 f=dict(schema='multifreeze100_v1',files={str(x):sha(x) for x in files},go_reset=GO_RESET,
 same_evaluator_per_pair=True,candidate_calls_cap=37,planned_games=sum(len(z['game_ids'])*11 for z in p['lanes'].values()),
 scope='Generic proof sole/immediate-win only; no K47 claim. Compact pair receipts; full parity diagnostics outside strength sample.')
 if FREEZE.exists():assert read(FREEZE)==f
 else:save(FREEZE,f)
 print(json.dumps(f,sort_keys=True))
def smoke():
 p=read(PLAN);out=dict(schema='multi100_smoke_v1',go_reset=GO_RESET,lanes={},go_reordering={})
 cwd=Path.cwd()
 try:
  for lane,z in p['lanes'].items():
   d=RUN/'smoke100'/lane;d.mkdir(parents=True,exist_ok=True);os.chdir(d)
   j=z['jobs'][0]
   with Quartz(lane) as q,Quartz(lane,OLD,'old') as old:
    arms=list(ARMS);random.Random(j['seed']).shuffle(arms)
    rs={a:q.query(j['h'],j,a) for a in arms};root_verify(q,j,rs)
    for a in ('B32','PL32','GUARD99','BROAD4'):
     x=old.query(j['h'],j,a);assert semantic(rs[a])==semantic(x),(lane,a)
    # Query order change and full receipt audit must preserve the root decision.
    for a in ('D100','GUARD99','D50'):
     x=q.query(j['h'],j,a,audit=a.startswith('D'))
     for k in ('move','calls','visits','route','original','root'):assert x.get(k)==rs[a].get(k),(lane,a,k)
    out['lanes'][lane]={'arms':{a:{k:r[k] for k in ('move','calls','visits','route')} for a,r in rs.items()},'old_parity':4,'reordered_queries':3}
   if lane.startswith('go'):
    # Fresh process includes first empty-board reset, then repeats and reverses.
    e=Evaluator(lane,'order');g=br.pyspiel.load_game(p['games'][lane]);rows=[]
    try:
     for i in [0,0,1,2,3,3,2,1,0,0]:
      jj=z['jobs'][i];s=br.replay(g,jj['h'],jj['fen']);v,w=e.evaluate(g,s,jj['h'],s.legal_actions(),None)
      rows.append(dict(id=i,value=v,raw=e.e.last_raw,inner_work=w))
     for i in range(4):assert len({json.dumps(x['value'],sort_keys=True) for x in rows if x['id']==i})==1,(lane,i)
    finally:e.close()
    out['go_reordering'][lane]=rows
   print('MULTI100_SMOKE',lane,flush=True)
 finally:os.chdir(cwd)
 out['source']=sha(Path(__file__));out['new_binary']=sha(NEW);out['status']='PASS';save(D/'MULTISMOKE100.json',out)
 return out
def lane_path(lane):return RUN/f'MULTI100_{lane}.jsonl.gz'
def lane_lock(lane):return D/f'MULTILOCK100_{lane}.json'
def worker(lane):
 f=check_freeze();p=read(PLAN);z=p['lanes'][lane];lock=lane_lock(lane)
 if lock.exists():
  x=read(lock);assert x['freeze']==sha(FREEZE) and sha(lane_path(lane))==x['sha256'];return x
 path=lane_path(lane)
 if path.exists():raise RuntimeError(f'Incomplete lane retained at {path}; inspect error and preserve before explicit rerun.')
 d=RUN/('scratch100_'+lane);d.mkdir(parents=True,exist_ok=True);os.chdir(d);ct=C.Counter()
 try:
  with Quartz(lane) as q,Quartz(lane,OLD,'old') as old,gzip.open(path,'wt',compresslevel=3) as out:
   def emit(x):out.write(json.dumps(x,separators=(',',':'),allow_nan=False)+'\n');out.flush()
   for j in z['jobs']:
    arms=list(ARMS);random.Random(j['seed']).shuffle(arms)
    rs={a:q.query(j['h'],j,a) for a in arms};root_verify(q,j,rs)
    old_checks={}
    for a in ('B32','PL32','GUARD99','BROAD4'):
     b=old.query(j['h'],j,a);assert semantic(b)==semantic(rs[a]),(lane,j['id'],a)
     old_checks[a]={k:b[k] for k in ('move','calls','visits','route','original')}
     ct.update(old_queries=1,diagnostic_calls=b['calls'])
    ct.update(roots=1,root_queries=len(ARMS),diagnostic_calls=sum(r['calls'] for r in rs.values()))
    emit(dict(kind='root',job=j,arms=rs,old_checks=old_checks))
   for i in z['game_ids']:
    j=z['jobs'][i];first=br.replay(q.g,j['h'],j['fen']).current_player()
    arms=[('B32',first)]+[(a,c) for a in ARMS[1:] for c in (first,1-first)]
    random.Random(j['seed']+100).shuffle(arms)
    for a,c in arms:
     g=play(q,j,a,c,z['horizon']);ct.update(games=1,terminal=int(g['terminal']),censored=int(not g['terminal']),game_calls=sum(r['receipt']['calls'] for r in g['rows']),moves=len(g['rows']))
     emit(dict(kind='game',**g))
    print('MULTI100_PROGRESS',lane,i,dict(ct),flush=True)
  assert ct['games']==11*len(z['game_ids'])
  x=dict(lane=lane,file=str(path),sha256=sha(path),freeze=sha(FREEZE),counts=dict(ct),status='completed')
  save(lock,x);print('MULTI100_DONE',lane,dict(ct),flush=True);return x
 except Exception:
  save(D/f'MULTIERROR100_{lane}.json',dict(lane=lane,counts=dict(ct),traceback=traceback.format_exc(),file=str(path),sha256=sha(path) if path.exists() else None))
  raise
def run(lanes,workers):
 check_freeze();assert read(D/'MULTISMOKE100.json')['status']=='PASS'
 launch=D/'MULTILAUNCH100.json';assert launch.exists(),'Parent C06 launch record required'
 assert read(launch)['freeze']==sha(FREEZE) and read(launch)['authorized'] is True
 p=read(PLAN);lanes=lanes or list(p['lanes']);assert set(lanes)<=set(p['lanes'])
 results=[];errors={}
 with ProcessPoolExecutor(max_workers=min(4,workers),mp_context=mp.get_context('spawn')) as ex:
  jobs={ex.submit(worker,lane):lane for lane in lanes}
  for future in as_completed(jobs):
   lane=jobs[future]
   try:results.append(future.result())
   except Exception as e:errors[lane]=repr(e);print('MULTI100_ERROR',lane,repr(e),flush=True)
 save(D/'MULTILOCK100.json',dict(files=results,errors=errors,freeze=sha(FREEZE)))
 if errors:raise RuntimeError(errors)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('command',choices=['smoke','freeze','run']);a.add_argument('--lanes',nargs='*');a.add_argument('--workers',type=int,default=4)
 z=a.parse_args()
 if z.command=='smoke':smoke()
 elif z.command=='freeze':freeze()
 else:run(z.lanes,z.workers)
